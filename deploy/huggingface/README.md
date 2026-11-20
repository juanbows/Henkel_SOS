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

Medido en septiembre, con los modelos de entonces: el pipeline completo tardaba
~11 s en CPU sobre una foto de 3835x2020 y devolvía el mismo resultado que en GPU
(158 caras sobre la fotografía de referencia, idéntico reparto por marca).

Los modelos de la ronda 8 detectan más cajas por foto (330 en la de referencia, 148 después de filtrar), y
el clasificador recorta cada una: **el tiempo en CPU con ellos no está medido.**
Conviene medirlo con `docker run` antes de elegir la máquina.
