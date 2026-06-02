# CUDA + PyTorch base (works on Tesla P100 / sm_60 and newer)
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/cache/hf \
    TORCH_HOME=/cache/torch

# System libs for OpenSlide / large_image / OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
        openslide-tools libopenslide0 \
        libgl1 libglib2.0-0 libgomp1 git curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
COPY requirements.txt /workspace/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY . /workspace
RUN pip install --no-cache-dir -e .

# default: run the full continuous-learning pipeline
ENTRYPOINT ["celllearn"]
CMD ["run"]
