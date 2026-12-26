# Full demo with Tesseract, EasyOCR and PaddleOCR on CPU.
#   docker build -t indicdoc . && docker run -p 7860:7860 indicdoc
FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends \
      tesseract-ocr tesseract-ocr-hin tesseract-ocr-kan libfribidi0 libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 app
WORKDIR /home/app/indicdoc
COPY requirements.txt requirements-paddle.txt ./
# CPU-only PyTorch keeps the image several gigabytes smaller.
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt -r requirements-paddle.txt
COPY --chown=app . .
USER app
# Download the models now, so the first visitor does not wait for them.
RUN python -c "import sys; sys.path.insert(0, 'src'); from indicdoc.engines import ENGINES; [ENGINES[e]().warm_up(l) for e in ('easyocr', 'paddleocr') for l in (['en'], ['en', 'hi'], ['en', 'kn'])]"
EXPOSE 7860
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
