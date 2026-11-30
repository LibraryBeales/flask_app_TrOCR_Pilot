"""
Configuration management for Cloud Run deployment.
All paths reference GCS buckets.
Local /tmp paths are used for ephemeral working files only.
"""
import os
import logging
from dataclasses import dataclass, field
from typing import Optional, Set

logger = logging.getLogger(__name__)

# GCS bucket names
MODELS_BUCKET  = os.environ.get('MODELS_BUCKET',  'textanalyzer-493314-models')
SCANS_BUCKET   = os.environ.get('SCANS_BUCKET',   'textanalyzer-493314-scans')

# GCS paths for models within models bucket
TROCR_SPANISH_GCS  = os.environ.get(
    'TROCR_SPANISH_GCS', 'gs://textanalyzer-493314-models/trocr_span/'
)
TROCR_FALLBACK_GCS = os.environ.get(
    'TROCR_FALLBACK_GCS', 'gs://textanalyzer-493314-models/ms_trocr/'
)
TEXTLINE_MODEL_GCS = os.environ.get(
    'TEXTLINE_MODEL_GCS', 'gs://textanalyzer-493314-models/model_final.pth'
)
SALAMANDRA_GCS     = os.environ.get(
    'SALAMANDRA_GCS', 'gs://textanalyzer-493314-models/salamandra-7b-Q5_K_M.gguf'
)

# Local cache directories inside container
# Cloud Run provides ephemeral disk at /tmp
LOCAL_CACHE_DIR        = os.environ.get('LOCAL_CACHE_DIR', '/tmp/ocr_cache')
TROCR_SPANISH_LOCAL    = os.path.join(LOCAL_CACHE_DIR, 'trocr_span')
TROCR_FALLBACK_LOCAL   = os.path.join(LOCAL_CACHE_DIR, 'ms_trocr')
TEXTLINE_MODEL_LOCAL   = os.path.join(LOCAL_CACHE_DIR, 'model_final.pth')
SALAMANDRA_LOCAL       = os.path.join(LOCAL_CACHE_DIR, 'salamandra.gguf')

# GCS prefixes within scans bucket
SCANS_PREFIX         = 'uploads/'
OUTPUTS_PREFIX       = 'outputs/'
LINE_SEGMENTS_PREFIX = 'line_segments/'
PREPROCESSED_PREFIX  = 'uploads-preprocessed/'

# Processing settings
FALLBACK_CHUNK_SIZE  = int(os.environ.get('FALLBACK_CHUNK_SIZE', '8000'))
LLM_TIMEOUT_SECONDS  = int(os.environ.get('LLM_TIMEOUT_SECONDS', '600'))
OLLAMA_MODEL         = os.environ.get('OLLAMA_MODEL', 'salamandra-7b')
MAX_FILE_SIZE        = 32 * 1024 * 1024  # 32MB

# File type configuration
ALLOWED_EXTENSIONS   = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'tiff', 'pdf'}
IMAGE_EXTENSIONS     = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'tiff'}

# API keys
GEMINI_API_KEY = os.environ.get('GEMINI_API_KEY')
HF_API_TOKEN   = os.environ.get('HF_API_TOKEN')


@dataclass
class AppConfig:
    # GCS bucket names
    models_bucket:  str = MODELS_BUCKET
    scans_bucket:   str = SCANS_BUCKET

    # GCS model paths
    trocr_spanish_gcs:  str = TROCR_SPANISH_GCS
    trocr_fallback_gcs: str = TROCR_FALLBACK_GCS
    textline_model_gcs: str = TEXTLINE_MODEL_GCS
    salamandra_gcs:     str = SALAMANDRA_GCS

    # Local cache paths (ephemeral /tmp)
    trocr_spanish_local:  str = TROCR_SPANISH_LOCAL
    trocr_fallback_local: str = TROCR_FALLBACK_LOCAL
    textline_model_local: str = TEXTLINE_MODEL_LOCAL
    salamandra_local:     str = SALAMANDRA_LOCAL

    # GCS prefixes
    scans_prefix:         str = SCANS_PREFIX
    outputs_prefix:       str = OUTPUTS_PREFIX
    line_segments_prefix: str = LINE_SEGMENTS_PREFIX
    preprocessed_prefix:  str = PREPROCESSED_PREFIX

    # Processing
    fallback_chunk_size:  int = FALLBACK_CHUNK_SIZE
    llm_timeout_seconds:  int = LLM_TIMEOUT_SECONDS
    ollama_model:         str = OLLAMA_MODEL
    max_file_size:        int = MAX_FILE_SIZE

    # API keys
    gemini_api_key: Optional[str] = GEMINI_API_KEY
    hf_api_token:   Optional[str] = HF_API_TOKEN

    # File settings
    allowed_extensions: Set[str] = field(
        default_factory=lambda: ALLOWED_EXTENSIONS
    )
    image_extensions: Set[str] = field(
        default_factory=lambda: IMAGE_EXTENSIONS
    )

    # Legacy - kept for compatibility with any routes that reference these
    @property
    def upload_folder(self) -> str:
        return os.path.join(LOCAL_CACHE_DIR, 'uploads')

    @property
    def inference_folder(self) -> str:
        return os.path.join(LOCAL_CACHE_DIR, 'outputs')

    @property
    def line_segments_folder(self) -> str:
        return os.path.join(LOCAL_CACHE_DIR, 'line_segments')

    @property
    def annotation_folder(self) -> str:
        return os.path.join(LOCAL_CACHE_DIR, 'annotations')


def get_config() -> AppConfig:
    return AppConfig()


def setup_directories(config: AppConfig) -> None:
    """Create local cache directories for ephemeral working files"""
    dirs = [
        LOCAL_CACHE_DIR,
        config.upload_folder,
        config.inference_folder,
        config.line_segments_folder,
        config.annotation_folder,
        TROCR_SPANISH_LOCAL,
        TROCR_FALLBACK_LOCAL,
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)


def print_config_summary(config: AppConfig) -> None:
    print("=" * 60)
    print("OCR APPLICATION CONFIGURATION - GOOGLE CLOUD RUN")
    print("=" * 60)
    print(f"Models Bucket:    gs://{config.models_bucket}/")
    print(f"Scans Bucket:     gs://{config.scans_bucket}/")
    print(f"TrOCR Model GCS:  {config.trocr_spanish_gcs}")
    print(f"Detectron2 Model: {config.textline_model_gcs}")
    print(f"Salamandra GCS:   {config.salamandra_gcs}")
    print(f"Ollama Model:     {config.ollama_model}")
    print(f"LLM Timeout:      {config.llm_timeout_seconds}s")
    print(f"Chunk Size:       {config.fallback_chunk_size}")
    print(f"Max File Size:    {config.max_file_size / (1024*1024):.0f}MB")
    print(f"Gemini API Key:   {'set' if config.gemini_api_key else 'not set'}")

    # Check Ollama
    try:
        import requests
        r = requests.get("http://localhost:11434", timeout=3)
        ollama_ok = "Ollama is running" in r.text
        print(f"Ollama Service:   {'running' if ollama_ok else 'not running'}")
    except Exception:
        print(f"Ollama Service:   not running")

    print("=" * 60)