# Fotos para la presentación: cuáles, cómo se eligieron y qué destapó la búsqueda

2026-11-20. Las fotos y la tabla de números para decir están en
[`runs/reports/presentacion/`](../runs/reports/presentacion/) (`LEEME.md`).

## Las fotos

| | Subir a la app | Resultado | Caras | Henkel | Nota de la revisión |
|---|---|---|---|---|---|
| Principal: góndola completa | `1_subir_gondola_completa.jpg` (`photo_002147`, Galaxy A07, 28-oct) | `1_resultado_gondola_completa.jpg` | 190 | 33,7 % | 7/10, la mejor |
| Acercamiento: dos estantes | `2_subir_acercamiento.jpg` (recorte de `photo_001305`, iPhone 16, 25-sep) | `2_resultado_acercamiento.jpg` | 48 | 20,8 % | 6/10, la más nítida (9/10) |

El modelo no vio ninguna de las dos al entrenar: son de los splits `test_time` y
`val_new`. Ninguna está entre las 8 del test ciego. Los resultados salen de la API tal
como corre hoy; subir el archivo `1_subir_...` o `2_subir_...` a la app da lo mismo.

**Ninguna es perfecta, y conviene saber dónde fallan:**
- **Góndola completa:** en la repisa de abajo, a la derecha, algunos tubos Topex y Sista
  legibles quedan como «No identificado». Arriba hay blísteres con un color dudoso.
- **Acercamiento:** quedan unas pocas cajas de más sobre los Sista. Hay 48 cajas para
  unos 36 envases de frente.

## Cómo se eligieron

1. **Candidatas, 366.** Son fotos de `val_new` y `test_time` que cumplen todo esto:
   - a resolución completa (lado mayor ≥ 4000 px) y sin la compresión de WhatsApp;
   - nítidas (varianza del laplaciano ≥ 1800) y con brillo medio entre 100 y 140.

   En total abarcan 23 días y 11 celulares. Las tablas de partida son
   `runs/reports/field_photo_selection.csv` y `field_photo_index.csv`.
2. **El sistema real sobre cada una.** Es el mismo de la API: detector a 2560 px con
   TTA, clasificador, filtro «No producto» y limpieza de duplicados.
3. **Puntaje para diapositiva.** No hay verdad etiquetada en estas fotos, así que no se
   mide acierto: se mide qué tan bien se va a ver. Suman puntos:
   - poco «No identificado» y confianza alta en la marca;
   - poca cartelería descartada y cajas grandes;
   - Henkel presente y al menos 3 o 4 marcas en la góndola.

   Restan las góndolas casi solo de Henkel, porque no muestran el reparto, y las que
   tienen demasiadas cajas para verlas de una mirada.
4. **Revisión visual independiente.** La hizo Claude, con la suscripción, en un proceso
   `claude -p` aparte por imagen: así ninguna imagen entra a una sesión interactiva
   (ver `docs/ronda8.md`, 3.2). Revisa cada resultado con criterio de diapositiva
   ejecutiva: nitidez, encuadre, recuadros sobre carteles, color de marca equivocado,
   duplicados y personas. Pone una nota y la lista de errores visibles.
5. **Recortes.** Para las mejores, el mismo revisor propone un recorte apaisado de 2 o
   3 estantes que evite los errores que listó. El recorte se vuelve a procesar entero,
   como si se subiera a la app.

Las respuestas de cada ronda están en `runs/reports/presentacion/seleccion/`:
`candidatas.csv`, `ranking_primera_pasada.csv`, `notas_1` a `notas_5` y
`recortes_propuestos.jsonl`.

## Lo que destapó la búsqueda

**Ronda 1** (`notas_1_...`): 16 fotos completas, con notas de 4 a 7. **Las 16**
señalaban lo mismo: varios recuadros sobre un mismo producto, uno para el tubo entero
y otros para la tapa o la mitad. Una decía «332 caras detectadas, se ven unos 80-90
productos».

Medido sobre el test ciego, el 36,9 % de las cajas del detector nuevo caía casi entera
dentro de otra (en el anterior, el 16,6 %). La evaluación por caja no lo veía, así que
las cifras reportadas hasta ese momento estaban infladas:
- 1,78 puntos de error de share;
- 94 % contra 72 % de recall;
- 314 caras en la demo de la calle 80.

De ahí salieron:
- `classify_brand.drop_duplicates` en la API;
- la evaluación por producto físico, `facings.pipeline.evaluate_blind_products`;
- las cifras corregidas de `docs/ronda8.md`.

**Ronda 2** (`notas_2_...`): con la primera versión de la limpieza, la mejor nota fue 7.

**Recortes** (`recortes_propuestos.jsonl`, `notas_3_...`): seguían quedando duplicados.
En los cuatro recortes, todas las cajas anidadas que sobrevivían eran del mismo tipo:
la caja chica tenía más confianza que la grande, y la regla solo descartaba la menos
confiable. La limpieza pasó a preferir el producto completo, salvo cuando la caja
grande contiene varios productos de altura completa.

Esa decisión se tomó con estas fotos, no con el test ciego, y después se midió una
sola vez en el test ciego: el error del share bajó de 2,32 a 1,80 puntos y los
duplicados de 140 a 73.

**Final** (`notas_4_...`, `notas_5_...`): la góndola completa `photo_002147` quedó con
la mejor nota (7) y la mayor de aciertos visibles. El recorte de `photo_001305`
quedó como acercamiento.

## Pendiente que salió de acá

**La escala con fotos recortadas.** La API procesa toda foto a 2560 px. En un recorte de
1.800 px eso es agrandarlo, y los productos quedan bastante más grandes que en
entrenamiento:

| Recorte de `photo_001305` | Cajas propuestas | Cajas tras los filtros |
|---|---|---|
| a 2560 px (lo que hace la API) | 164 | 48 |
| a 1280 px | 133 | 38 |

El revisor contó unos 36 envases. Elegir la escala según el tamaño de la imagen
probablemente ayuda, pero hay que validarlo con fotos etiquetadas que no sean las del
test ciego.

## Cómo repetirlo

```bash
# 1-3: candidatas, sistema y ranking (~20 min de GPU para 366 fotos; reanudable)
python scripts/presentacion/puntuar_fotos.py --output-dir runs/reports/presentacion/seleccion

# resultados dibujados, sin servidor y sin guardar nada en Supabase
python scripts/render_demo.py --local --max-width 2000 \
  --photo data/interim/normalized_photos/photo_002147.jpg --output /tmp/revisar/photo_002147.jpg

# 4: revisión visual con la suscripción (unos 2 minutos por imagen)
python scripts/presentacion/revisar_con_claude.py nota --out notas.jsonl /tmp/revisar/*.jpg

# 5: recortes que eviten los errores listados, y su resultado
python scripts/presentacion/revisar_con_claude.py recorte --out recortes.jsonl \
  --notas notas.jsonl --crops-dir /tmp/recortes /tmp/revisar/photo_002147.jpg
python scripts/render_demo.py --local --photo /tmp/recortes/photo_002147_recorte.jpg --output /tmp/res.jpg
```

Las notas de la revisión son de un solo revisor, Claude, no de personas, y varían un
punto entre corridas. Sirven para ordenar candidatas, no como medida de calidad del
modelo. La medida del modelo es el test ciego.
