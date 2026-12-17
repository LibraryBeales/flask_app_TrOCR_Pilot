FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y \
    python3 python3-dev python3-venv python3-pip \
    git curl zstd poppler-utils \
    libgl1-mesa-glx libglib2.0-0 libsm6 \
    libxext6 libxrender-dev libgomp1 \
    build-essential ninja-build \
    && rm -rf /var/lib/apt/lists/*

# Install Ollama
RUN curl -fsSL https://ollama.com/install.sh | sh

WORKDIR /app

# Upgrade pip/wheel/setuptools first
RUN python3 -m pip install --no-cache-dir --upgrade pip setuptools wheel

# Install PyTorch with CUDA 12.4 first so Detectron2 builds against it
RUN python3 -m pip install --no-cache-dir torch torchvision \
    --index-url https://download.pytorch.org/whl/cu124

# Install Python dependencies
COPY requirements_cloud.txt .
RUN python3 -m pip install --no-cache-dir -r requirements_cloud.txt

# Install Detectron2 against the pre-installed PyTorch 1234
RUN python3 -m pip install --no-cache-dir --no-build-isolation \
    'git+https://github.com/facebookresearch/detectron2.git'

# Fail the build immediately if any core ML library cannot be imported
RUN python3 -c "import torch, torchvision, detectron2; from transformers import TrOCRProcessor, VisionEncoderDecoderModel; print('ALL ML IMPORTS OK:', torch.__version__)"

# Copy application code
COPY flask_app_updated/ ./flask_app_updated/

# Copy startup script
COPY startup_cloudrun.sh /app/startup_cloudrun.sh
RUN sed -i 's/\r$//' /app/startup_cloudrun.sh && chmod +x /app/startup_cloudrun.sh

EXPOSE 5000

CMD ["./startup_cloudrun.sh"]