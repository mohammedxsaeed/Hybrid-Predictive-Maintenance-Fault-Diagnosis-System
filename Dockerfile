FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0

WORKDIR /app

COPY requirements.txt .

# Install the CPU wheel for PyTorch so the image does not pull CUDA runtime packages.
RUN python -m pip install --upgrade pip \
    && grep -v '^torch\s*$' requirements.txt > /tmp/requirements-no-torch.txt \
    && python -m pip install -r /tmp/requirements-no-torch.txt \
    && python -m pip install --index-url https://download.pytorch.org/whl/cpu torch \
    && rm -f /tmp/requirements-no-torch.txt

COPY . .

EXPOSE 8501

CMD ["sh", "-c", "streamlit run app.py --server.port=${PORT:-8501}"]
