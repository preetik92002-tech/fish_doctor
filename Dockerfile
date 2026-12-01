# Fish Doctor web app image.
# Works on Hugging Face Spaces (Docker SDK), Render, Railway, Google Cloud Run, AWS App Runner, etc.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/home/user

# git is needed to install the CLIP package; libgl/libglib are needed by OpenCV.
RUN apt-get update && apt-get install -y --no-install-recommends git libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Run as a normal user (required by Hugging Face Spaces, safer everywhere).
RUN useradd -m -u 1000 user
WORKDIR /home/user/app

# CPU-only PyTorch keeps the image much smaller than the default CUDA build.
COPY requirements.txt .
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

COPY --chown=user . .
USER user

# Download the CLIP text model at build time so the first visitor does not wait.
RUN python -c "import clip; clip.load('ViT-B/32', device='cpu')"

EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
