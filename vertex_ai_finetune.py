"""
Vertex AI fine-tuning launcher for TrOCR and Salamandra.
Reads training data from GCS and launches managed training jobs.
"""
import os
import json
import argparse
from google.cloud import aiplatform, storage

PROJECT_ID    = os.environ.get('GOOGLE_CLOUD_PROJECT', 'textanalyzer-493314')
REGION        = os.environ.get('VERTEX_REGION', 'us-central1')
MODELS_BUCKET = 'textanalyzer-493314-models'
SCANS_BUCKET  = 'textanalyzer-493314-scans'

aiplatform.init(project=PROJECT_ID, location=REGION)


def extract_training_data_from_gcs(output_gcs_path: str) -> int:
    """
    Extract training pairs from GCS inference JSON files.
    Writes training JSONL to output_gcs_path.
    Returns number of pairs extracted.
    """
    client     = storage.Client()
    bucket     = client.bucket(SCANS_BUCKET)
    blobs      = list(client.list_blobs(SCANS_BUCKET, prefix='outputs/'))

    pairs  = []
    for blob in blobs:
        if not blob.name.endswith('.json') or 'manifest' in blob.name:
            continue
        try:
            data = json.loads(blob.download_as_text())
            if not data.get('manually_edited'):
                continue
            for seg in data.get('line_segments', []):
                raw      = seg.get('ocr_text', '').strip()
                corrected = seg.get('ocr_text_manual', '').strip()
                if raw and corrected and raw != corrected:
                    pairs.append({'input': raw, 'output': corrected})
        except Exception as e:
            print(f"Skipping {blob.name}: {e}")

    if not pairs:
        raise ValueError("No training pairs found. Review more documents first.")

    # Write as JSONL to GCS
    jsonl = '\n'.join(json.dumps(p, ensure_ascii=False) for p in pairs)
    path  = output_gcs_path.replace('gs://', '')
    parts = path.split('/', 1)
    client.bucket(parts[0]).blob(parts[1]).upload_from_string(
        jsonl.encode('utf-8'),
        content_type='application/jsonl'
    )

    print(f"Extracted {len(pairs)} training pairs to {output_gcs_path}")
    return len(pairs)


def launch_trocr_finetune(training_data_gcs: str,
                           base_model_gcs: str,
                           output_model_gcs: str,
                           epochs: int = 10):
    """Launch a Vertex AI Custom Training Job for TrOCR fine-tuning"""

    job = aiplatform.CustomPythonPackageTrainingJob(
        display_name="trocr-finetune",
        python_package_gcs_uri=f"gs://{MODELS_BUCKET}/training_packages/trocr_trainer.tar.gz",
        python_module_name="trainer.train_trocr",
        container_uri="us-docker.pkg.dev/vertex-ai/training/pytorch-gpu.2-1:latest",
    )

    model = job.run(
        args=[
            f"--training_data={training_data_gcs}",
            f"--base_model={base_model_gcs}",
            f"--output_dir={output_model_gcs}",
            f"--epochs={epochs}",
            "--batch_size=8",
            "--learning_rate=5e-5",
        ],
        replica_count=1,
        machine_type="n1-standard-8",
        accelerator_type="NVIDIA_L4",
        accelerator_count=1,
        base_output_dir=output_model_gcs,
        sync=False
    )

    print(f"TrOCR fine-tuning job launched: {job.display_name}")
    print(f"Output will be saved to: {output_model_gcs}")
    return job


def launch_salamandra_finetune(training_data_gcs: str,
                                base_model_gcs: str,
                                output_model_gcs: str,
                                epochs: int = 3):
    """Launch a Vertex AI Custom Training Job for Salamandra fine-tuning"""

    job = aiplatform.CustomPythonPackageTrainingJob(
        display_name="salamandra-finetune",
        python_package_gcs_uri=f"gs://{MODELS_BUCKET}/training_packages/salamandra_trainer.tar.gz",
        python_module_name="trainer.train_salamandra",
        container_uri="us-docker.pkg.dev/vertex-ai/training/pytorch-gpu.2-1:latest",
    )

    model = job.run(
        args=[
            f"--training_data={training_data_gcs}",
            f"--base_model={base_model_gcs}",
            f"--output_dir={output_model_gcs}",
            f"--epochs={epochs}",
            "--batch_size=4",
            "--gradient_accumulation_steps=4",
            "--learning_rate=2e-4",
            "--lora_r=16",
        ],
        replica_count=1,
        machine_type="a2-highgpu-1g",
        accelerator_type="NVIDIA_TESLA_A100",
        accelerator_count=1,
        base_output_dir=output_model_gcs,
        sync=False
    )

    print(f"Salamandra fine-tuning job launched: {job.display_name}")
    print(f"Output will be saved to: {output_model_gcs}")
    return job


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Launch Vertex AI fine-tuning jobs"
    )
    parser.add_argument(
        '--model', choices=['trocr', 'salamandra'],
        required=True
    )
    parser.add_argument('--epochs', type=int, default=5)
    args = parser.parse_args()

    training_data_gcs = f"gs://{SCANS_BUCKET}/training_data/pairs.jsonl"
    num_pairs = extract_training_data_from_gcs(training_data_gcs)
    print(f"Training data ready: {num_pairs} pairs")

    if args.model == 'trocr':
        launch_trocr_finetune(
            training_data_gcs=training_data_gcs,
            base_model_gcs=f"gs://{MODELS_BUCKET}/trocr_span/",
            output_model_gcs=f"gs://{MODELS_BUCKET}/trocr_finetuned/",
            epochs=args.epochs
        )

    elif args.model == 'salamandra':
        launch_salamandra_finetune(
            training_data_gcs=training_data_gcs,
            base_model_gcs=f"gs://{MODELS_BUCKET}/salamandra-original/",
            output_model_gcs=f"gs://{MODELS_BUCKET}/salamandra-finetuned/",
            epochs=args.epochs
        )