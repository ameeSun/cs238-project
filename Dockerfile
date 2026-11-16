FROM python:3.9.25-slim-bookworm@sha256:a02e9c5406c416c504d6c9a1a306ff4080c3173f1008d192f953bd20382a2d5c

ENV PYTHONUNBUFFERED=1 \
    ALE_PY_ROM_DIR=/workspace/roms

# GUI libraries satisfy the original OpenCV wheel; evaluation remains headless.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

RUN python -m pip install --no-cache-dir pip==25.2 \
    && python -m pip install --no-cache-dir torch==1.11.0+cpu --index-url https://download.pytorch.org/whl/cpu

COPY requirements-modern.txt /opt/study/requirements-modern.txt
RUN python -m pip install --no-cache-dir --only-binary=numpy,opencv-python,ale-py -r /opt/study/requirements-modern.txt

COPY pyproject.toml /opt/study/pyproject.toml
COPY switching /opt/study/switching
RUN python -m pip install --no-cache-dir '/opt/study[dev,plots]'

# Mount the checkout here; licensed ROMs are discovered from a local ignored folder.
# No ROMs, checkpoints, credentials, or results enter the image build context.
WORKDIR /workspace
CMD ["python", "-m", "switching", "doctor"]
