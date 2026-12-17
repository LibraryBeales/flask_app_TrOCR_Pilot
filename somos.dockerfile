FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y \
    python3.11 python3.11-venv python3-pip \
    git curl zstd \
    libgl1-mesa-glx libglib2.0-0 libsm6 \
    libxext6 libxrender-dev libgomp1 \
    build-essential ninja-build \
    && rm -rf /var/lib/apt/lists/*

# Install Ollama
RUN curl -fsSL https://ollama.com/install.sh | sh

WORKDIR /app

# Install Python dependencies
COPY requirements_cloud.txt .
RUN pip3 install --no-cache-dir -r requirements_cloud.txt

# Install PyTorch with CUDA
RUN pip3 install torch torchvision \
    --index-url https://download.pytorch.org/whl/cu124

# Install Detectron2
RUN pip3 install 'git+https://github.com/facebookresearch/detectron2.git'

# Install GCS dependencies
RUN pip3 install google-cloud-storage google-cloud-aiplatform

# Copy application code
COPY flask_app_updated/ ./flask_app_updated/

# Copy startup script
COPY startup_cloudrun.sh .
RUN chmod +x startup_cloudrun.sh

EXPOSE 5000

CMD ["./startup_cloudrun.sh"]