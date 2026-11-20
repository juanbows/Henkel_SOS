# API de inferencia de Henkel SOS para Hugging Face Spaces (CPU, plan gratuito).
#
# Por que aca y no en Vercel: una funcion de Vercel topa en 250 MB y solo torch
# pesa 1,2 GB. Medido en septiembre con los modelos de entonces: ~9 s en CPU con
# 2 hilos y exactamente las mismas 158 caras que en GPU. Con los modelos de la
# ronda 8 (mas cajas por foto) el tiempo en CPU no esta medido.
FROM python:3.11-slim

# libgl/libglib: opencv los pide aun en la variante headless.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Spaces corre el contenedor como uid 1000; /app y las caches tienen que ser
# suyas o timm no puede escribir el backbone descargado y el arranque falla.
RUN useradd -m -u 1000 user
ENV HOME=/home/user \
    HF_HOME=/home/user/.cache/huggingface \
    PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2

WORKDIR /app

COPY --chown=user deploy/huggingface/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user src/ /app/src/
COPY --chown=user runs/detection/active_model.json /app/runs/detection/active_model.json
COPY --chown=user runs/detect/runs/detection/round8_e30/weights/best.pt \
                  /app/runs/detect/runs/detection/round8_e30/weights/best.pt
COPY --chown=user runs/recognition/brand_r8_v2/ \
                  /app/runs/recognition/brand_r8_v2/

USER user

# El best.pt del clasificador guarda solo lo entrenado (stages.3 y la cabeza, ~30 MB):
# el resto del backbone ConvNeXt son pesos de timm que se bajan de HuggingFace. Bajarlos aca, en build,
# y no en el primer request: los Spaces gratuitos se duermen a las 48 h y el
# despertar no puede quedar esperando una descarga de 110 MB.
RUN python -c "import timm; timm.create_model('convnext_tiny', pretrained=True)"

EXPOSE 7860
CMD ["uvicorn", "facings.app.api:app", "--host", "0.0.0.0", "--port", "7860"]
