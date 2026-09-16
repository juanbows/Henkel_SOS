---
title: Henkel SOS API
emoji: 🔩
colorFrom: red
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
short_description: API de deteccion de facings y participacion por marca
---

# Henkel SOS — API de inferencia

Backend del auditor de góndolas. Detecta cada cara de producto y le asigna
marca (Henkel, Afix, Sika, Topex, Otros, No identificado).

Lo consume el frontend en <https://henkel-sos.vercel.app>.

## Endpoints

- `GET /health`
- `POST /api/captures` — `store_name` y `photo` (multipart)
- `GET /api/captures?limit=20`

## Por qué corre en CPU

El pipeline completo tarda ~11 s en CPU sobre una foto de 3835x2020 y devuelve
el mismo resultado que en GPU: 158 caras sobre la fotografía de referencia, con
idéntico reparto por marca. No hace falta GPU para servir, solo para entrenar.
