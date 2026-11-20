# Alternativas de la calle 80

Las siete fotografías del punto de venta, procesadas con el sistema activo y **sin
encuadre**. Sirven para dos cosas: probar la aplicación desde otra máquina, y tener
respuesta si en una presentación alguien pide ver una góndola distinta.

Sistema activo desde el 2026-11-20: detector `round8_e30`, clasificador
`brand_r8_v2` con el filtro «No producto» y la limpieza de duplicados (ver
`docs/ronda8.md`). Las imágenes se
generaron con `scripts/render_demo.py` por el mismo camino de la API, sin guardar la
captura en Supabase.

## Qué devuelve cada una

| Foto | Caras | Henkel | Afix | Topex | Sika | Otros | No ident. |
|---|---|---|---|---|---|---|---|
| photo_000307 | 259 | 16,6 % | 12,4 % | 22,4 % | 27,4 % | 7,3 % | 13,9 % |
| photo_000308 | 235 | 19,2 % | 13,6 % | 21,7 % | 24,3 % | 7,2 % | 14,0 % |
| photo_000309 | 239 | 16,3 % | 13,0 % | 24,7 % | 29,3 % | 5,0 % | 11,7 % |
| photo_000310 | 273 | 16,8 % | 11,0 % | 23,8 % | 26,4 % | 4,4 % | 17,6 % |
| **photo_000311** | 244 | 28,7 % | 19,3 % | 22,9 % | 12,3 % | 3,3 % | 13,5 % |
| photo_000312 | 257 | 15,9 % | 12,1 % | 23,0 % | 24,5 % | 5,4 % | 19,1 % |
| **photo_000313** | 233 | 28,3 % | 22,3 % | 22,8 % | 11,6 % | 4,3 % | 10,7 % |

Los `.jpg` de esta carpeta son esas salidas. `referencia.csv` tiene la misma tabla.

## Cómo leerlas

**photo_000313 es la de la presentación.** Acá sale con 233 caras y no con las 148
del entregable porque la versión de la demostración va recortada a los tres estantes
centrales (`runs/reports/GONDOLA_CALLE80.jpg`).

**photo_000311 es la segunda opción**, con la participación de Henkel más alta de
las siete.

**Frente al sistema anterior** (222 caras en la 313), el conteo es parecido. El
detector nuevo encuentra más productos distintos, pero el anterior también contaba
duplicados (un 17 % de sus cajas). Lo que cambia es el acierto de marca, de 64 a
88 % en el test ciego, y la fracción «No identificado», que baja de 14-26 % a
11-19 %, porque el filtro «No producto» saca la cartelería que antes se contaba como
caras.

## Para probar desde otra máquina

Las fotografías originales están en `data/raw/campo/calle80/`. Se pueden subir tal cual a la
aplicación: no hace falta normalizarlas ni recortarlas, aunque el resultado va a
ser el de esta tabla y no el del entregable.

Para reproducir exactamente la imagen de la presentación hay que usar
`runs/reports/GONDOLA_CALLE80.jpg`, que ya viene recortada.

Las salidas del sistema anterior (`round5_clean` + `convnext_tiny_sku_embeddings`)
siguen en el historial de git, en el commit `b68a791`.
