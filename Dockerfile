FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STREAMLIT_SERVER_HEADLESS=true

RUN useradd -m -u 1000 user
WORKDIR /home/user/app

COPY --chown=user:user requirements.txt ./requirements.txt

# Install CPU-only PyTorch wheels to keep Space image size and build time small,
# then install the remaining app dependencies without pulling GPU/CUDA packages.
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu \
        "torch>=2.2.0" "torchvision>=0.17.0" && \
    pip install \
        "numpy>=1.26.0" \
        "pandas>=2.1.0" \
        "pillow>=10.2.0" \
        "scikit-learn>=1.4.0" \
        "streamlit>=1.50.0" \
        "plotly>=5.24.0" \
        "fpdf2>=2.7.0" \
        "uharfbuzz>=0.40.0" \
        "pymupdf>=1.24.0" \
        "google-genai>=1.0.0" \
        "pydantic>=2.0.0" \
        "edge-tts>=7.0.0"

COPY --chown=user:user . .

USER user
ENV HOME=/home/user \
    PATH="/home/user/.local/bin:${PATH}"

EXPOSE 7860

CMD ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true", "--server.enableXsrfProtection=false", "--server.enableCORS=false"]
