# Alternativas de la calle 80

Las siete fotografías del punto de venta, procesadas con el sistema activo y **sin
encuadre**. Sirven para dos cosas: probar la aplicación desde otra máquina, y tener
respuesta si en una presentación alguien pide ver una góndola distinta.

Sistema activo desde el 2026-11-20: detector `round8_e30` y clasificador
`brand_r8_v2` con el filtro «No producto» (ver `docs/ronda8.md`). Las imágenes se
generaron con `scripts/render_demo.py` por el mismo camino de la API, sin guardar la
captura en Supabase.

## Qué devuelve cada una

| Foto | Caras | Henkel | Afix | Topex | Sika | Otros | No ident. |
|---|---|---|---|---|---|---|---|
| photo_000307 | 581 | 20,0 % | 12,9 % | 23,9 % | 20,7 % | 8,4 % | 14,1 % |
| photo_000308 | 415 | 18,6 % | 14,9 % | 22,9 % | 19,5 % | 8,7 % | 15,4 % |
| photo_000309 | 449 | 14,9 % | 15,6 % | 28,5 % | 22,0 % | 6,5 % | 12,5 % |
| photo_000310 | 589 | 18,5 % | 14,1 % | 26,3 % | 18,7 % | 6,3 % | 16,1 % |
| **photo_000311** | 415 | **26,2 %** | 22,4 % | 27,0 % | 9,4 % | 2,2 % | 12,8 % |
| photo_000312 | 526 | 16,4 % | 14,1 % | 26,0 % | 18,6 % | 6,3 % | 18,6 % |
| **photo_000313** | 456 | **27,9 %** | 26,3 % | 27,4 % | 6,6 % | 2,2 % | 9,6 % |

Los `.jpg` de esta carpeta son esas salidas. `referencia.csv` tiene la misma tabla.

## Cómo leerlas

**photo_000313 es la de la presentación.** Acá sale con 456 caras y no con las 314
del entregable porque la versión de la demostración va recortada a los tres estantes
centrales (`runs/reports/GONDOLA_CALLE80.jpg`).

**photo_000311 es la segunda opción**, con la participación de Henkel más alta
después de la 313.

**El conteo casi se duplicó respecto del sistema anterior** (222 caras en la 313,
ahora 456). No es ruido: en el test ciego el detector nuevo encuentra el 94 % de los
productos que encontró cualquiera de los dos detectores, contra el 72 % del anterior,
con más precisión (92 % contra 86 % de cajas que son producto). Lo que suma son
productos tapados, de lado o lejanos que antes no veía.

**La fracción «No identificado» bajó** (de 14 a 26 % antes, de 10 a 19 % ahora),
porque el filtro «No producto» saca la cartelería y las bandejas con ficha impresa
que antes se contaban como caras.

## Para probar desde otra máquina

Las fotografías originales están en `fotos80/`. Se pueden subir tal cual a la
aplicación: no hace falta normalizarlas ni recortarlas, aunque el resultado va a
ser el de esta tabla y no el del entregable.

Para reproducir exactamente la imagen de la presentación hay que usar
`runs/reports/GONDOLA_CALLE80.jpg`, que ya viene recortada.

Las salidas del sistema anterior (`round5_clean` + `convnext_tiny_sku_embeddings`)
siguen en el historial de git, en el commit `b68a791`.
