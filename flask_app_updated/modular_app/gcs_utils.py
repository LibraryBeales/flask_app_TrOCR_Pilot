"""
Google Cloud Storage utilities for the OCR pipeline.
Handles all file I/O between the application and GCS buckets.
"""
import os
import io
import logging
import tempfile
from pathlib import Path
from typing import Optional, List

from google.cloud import storage

logger = logging.getLogger(__name__)

# Bucket names
MODELS_BUCKET  = os.environ.get('MODELS_BUCKET',  'textanalyzer-493314-models')
SCANS_BUCKET   = os.environ.get('SCANS_BUCKET',   'textanalyzer-493314-scans')

# GCS path prefixes within scans bucket
SCANS_PREFIX         = os.environ.get('SCANS_PREFIX',         'uploads/')
OUTPUTS_PREFIX       = os.environ.get('OUTPUTS_PREFIX',       'outputs/')
LINE_SEGMENTS_PREFIX = os.environ.get('LINE_SEGMENTS_PREFIX', 'line_segments/')
PREPROCESSED_PREFIX  = os.environ.get('PREPROCESSED_PREFIX',  'uploads-preprocessed/')

_client = None

def get_client() -> storage.Client:
    """Get or create a GCS client"""
    global _client
    if _client is None:
        _client = storage.Client()
    return _client


def download_to_temp(bucket_name: str, blob_name: str,
                     suffix: str = '') -> str:
    """
    Download a GCS file to a local temp file.
    Returns the local temp file path.
    Caller is responsible for deleting the temp file.
    """
    client = get_client()
    bucket = client.bucket(bucket_name)
    blob   = bucket.blob(blob_name)

    tmp = tempfile.NamedTemporaryFile(
        delete=False, suffix=suffix or Path(blob_name).suffix
    )
    blob.download_to_file(tmp)
    tmp.close()
    logger.info(f"Downloaded gs://{bucket_name}/{blob_name} to {tmp.name}")
    return tmp.name


def download_folder_to_temp(bucket_name: str,
                             prefix: str,
                             local_dir: str) -> str:
    """
    Download all files under a GCS prefix to a local directory.
    Returns local_dir path.
    """
    client = get_client()
    bucket = client.bucket(bucket_name)
    os.makedirs(local_dir, exist_ok=True)

    blobs = list(client.list_blobs(bucket_name, prefix=prefix))
    for blob in blobs:
        relative = blob.name[len(prefix):]
        if not relative:
            continue
        local_path = os.path.join(local_dir, relative)
        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        blob.download_to_filename(local_path)

    logger.info(
        f"Downloaded {len(blobs)} files from "
        f"gs://{bucket_name}/{prefix} to {local_dir}"
    )
    return local_dir


def upload_file(local_path: str, bucket_name: str,
                blob_name: str, content_type: str = None) -> str:
    """
    Upload a local file to GCS.
    Returns the GCS URI gs://bucket/blob.
    """
    client = get_client()
    bucket = client.bucket(bucket_name)
    blob   = bucket.blob(blob_name)

    kwargs = {}
    if content_type:
        kwargs['content_type'] = content_type

    blob.upload_from_filename(local_path, **kwargs)
    gcs_uri = f"gs://{bucket_name}/{blob_name}"
    logger.info(f"Uploaded {local_path} to {gcs_uri}")
    return gcs_uri


def upload_bytes(data: bytes, bucket_name: str,
                 blob_name: str, content_type: str = 'application/octet-stream') -> str:
    """Upload raw bytes to GCS"""
    client = get_client()
    bucket = client.bucket(bucket_name)
    blob   = bucket.blob(blob_name)
    blob.upload_from_string(data, content_type=content_type)
    return f"gs://{bucket_name}/{blob_name}"


def upload_string(text: str, bucket_name: str,
                  blob_name: str) -> str:
    """Upload a string as UTF-8 text to GCS"""
    return upload_bytes(
        text.encode('utf-8'), bucket_name, blob_name,
        content_type='text/plain; charset=utf-8'
    )


def download_bytes(bucket_name: str, blob_name: str) -> Optional[bytes]:
    """Download a GCS file as raw bytes"""
    try:
        client = get_client()
        bucket = client.bucket(bucket_name)
        blob   = bucket.blob(blob_name)
        return blob.download_as_bytes()
    except Exception as e:
        logger.warning(f"Could not download gs://{bucket_name}/{blob_name}: {e}")
        return None


def download_string(bucket_name: str, blob_name: str) -> Optional[str]:
    """Download a GCS file as a UTF-8 string"""
    data = download_bytes(bucket_name, blob_name)
    return data.decode('utf-8') if data else None


def blob_exists(bucket_name: str, blob_name: str) -> bool:
    """Check if a blob exists in GCS"""
    client = get_client()
    bucket = client.bucket(bucket_name)
    blob   = bucket.blob(blob_name)
    return blob.exists()


def list_blobs(bucket_name: str, prefix: str = '') -> List[str]:
    """List all blob names under a prefix"""
    client = get_client()
    return [
        b.name for b in client.list_blobs(bucket_name, prefix=prefix)
    ]


def get_signed_url(bucket_name: str, blob_name: str,
                   expiration_minutes: int = 60) -> str:
    """
    Generate a signed URL for temporary public access to a GCS file.
    Useful for serving line segment images to the browser.
    """
    import datetime
    client  = get_client()
    bucket  = client.bucket(bucket_name)
    blob    = bucket.blob(blob_name)
    url     = blob.generate_signed_url(
        expiration=datetime.timedelta(minutes=expiration_minutes),
        method='GET',
        version='v4'
    )
    return url


def ensure_model_downloaded(gcs_path: str, local_dir: str) -> str:
    """
    Ensure a model is available locally, downloading from GCS if needed.
    gcs_path format: gs://bucket-name/path/to/model/
    Returns local directory path.
    """
    if os.path.exists(local_dir) and os.listdir(local_dir):
        logger.info(f"Model already cached at {local_dir}")
        return local_dir

    # Parse bucket and prefix from gs:// path
    path = gcs_path.replace('gs://', '')
    parts = path.split('/', 1)
    bucket_name = parts[0]
    prefix      = parts[1] if len(parts) > 1 else ''

    logger.info(f"Downloading model from {gcs_path} to {local_dir}")
    return download_folder_to_temp(bucket_name, prefix, local_dir)