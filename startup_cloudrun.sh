#!/bin/bash
set -e

echo "Starting Ollama..."
ollama serve &
sleep 8

echo "Pulling Salamandra from GCS via Ollama Modelfile..."
# Download GGUF from GCS to /tmp
python3 -c "from google.cloud import storage; storage.Client().bucket('textanalyzer-493314-models').blob('salamandra/salamandra-7b-f16.gguf').download_to_filename('/tmp/salamandra.gguf')"

cat > /tmp/Modelfile << EOF
FROM /tmp/salamandra.gguf
PARAMETER num_ctx 8192
PARAMETER num_gpu 99
SYSTEM "Eres un especialista en documentos historicos en espanol."
EOF

ollama create salamandra-7b -f /tmp/Modelfile
rm -f /tmp/salamandra.gguf
echo "Salamandra model registered with Ollama"

# Set environment variables
export MODELS_BUCKET="textanalyzer-493314-models"
export SCANS_BUCKET="textanalyzer-493314-scans"
export OLLAMA_MODEL="salamandra-7b"
export SALAMANDRA_GCS="gs://textanalyzer-493314-models/salamandra/salamandra-7b-f16.gguf"
export LLM_TIMEOUT_SECONDS="600"
export LOCAL_CACHE_DIR="/tmp/ocr_cache"
export TROCR_SPANISH_GCS="gs://textanalyzer-493314-models/trocr_span/"
export TROCR_FALLBACK_GCS="gs://textanalyzer-493314-models/ms_trocr/"
export TEXTLINE_MODEL_GCS="gs://textanalyzer-493314-models/model_final.pth"

echo "Starting Flask application..."
cd /app/flask_app_updated
python3 app_final.py