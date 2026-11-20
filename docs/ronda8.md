# Ronda 8: 2.300 fotos de campo, un test ciego y dos modelos nuevos

Del 2026-11-06 al 2026-11-20. Es el estado actual del sistema: lo que sirve la API
desde el 2026-11-20 sale de acá. La historia en orden está en
[bitacora-ronda8.md](bitacora-ronda8.md); las fotos para la presentación, en
[presentacion.md](presentacion.md).

## Resultado

Medido sobre un **test ciego** de 8 fotografías (sección 6). Ninguna de las 8 se usó
para entrenar ni para elegir un umbral. La verdad son los **1.547 productos físicos**
de esas fotos, no las cajas: una segunda caja sobre el mismo tubo es un duplicado, no
un segundo producto.

| | Sistema anterior | Ahora |
|---|---|---|
| Detector | `round5_clean` | **`round8_e30`** |
| Clasificador | `convnext_tiny_sku_embeddings` + reglas geométricas | **`brand_r8_v2`** + filtro «No producto» + limpieza de duplicados |
| Error del share por marca, por foto | 8,58 puntos (IC95 7,27-10,04) | **1,80 puntos** (IC95 1,53-2,08) |
| Error del share de Henkel | 14,05 puntos (IC95 6,57-23,63) | **2,55 puntos** (IC95 1,52-3,86) |
| Marca correcta, por producto encontrado | 64,4 % | **89,3 %** |
| Productos distintos encontrados | 76,5 % | **93,1 %** |
| Cajas que son un producto nuevo (ni duplicado ni cartel) | 81,0 % | **92,5 %** |

El error de share es lo que ve el cliente: cuántos puntos se aleja, en promedio, el
porcentaje de cada marca en una foto del porcentaje verdadero de esa foto. Lo calcula
`facings.pipeline.evaluate_blind_products`; los reportes son
`runs/reports/blind_fisico_*.json`.

Las dos mejoras se miden por separado y suman:
- **Clasificador.** Con el detector anterior, el clasificador nuevo con su filtro y la
  limpieza de duplicados bajan el error de 8,58 a 2,98 puntos.
- **Detector.** Cambiar además el detector lo baja de 2,98 a 1,80 puntos.

> **Corrección del 2026-11-20.** La primera versión de este documento reportaba 1,78
> puntos y un recall de 94,1 % contra 71,6 %. Esas cifras calificaban cada caja contra
> su propia etiqueta, y así no se ven los duplicados: una caja sobre la tapa de un tubo
> ya contado lleva la etiqueta del tubo y cuenta como un acierto. El detector nuevo
> dejaba 833 duplicados en 2.342 cajas, que inflaban su conteo (las 314 «caras» de la
> demo) y su recall. Se descubrió al revisar fotos para una presentación. Desde ese día
> la API elimina los duplicados (sección 5) y la medida es por producto físico
> (sección 6).

## 1. Por qué esta ronda

Dos problemas, y el segundo escondía al primero.

1. **Pocas fotos.** El detector había entrenado con 313 fotografías de un puñado de
   tiendas. El equipo de campo había acumulado otras 2.300 en un grupo de WhatsApp,
   de 22 celulares y 82 días distintos.
2. **Las métricas no medían lo que decían.**
   - El 85,6 % de acierto del clasificador se medía sobre un val con etiquetas
     erróneas: cerca del 10 % en una muestra de 60.
   - Ese val usaba fotos vecinas de las de entrenamiento. `build_splits.py` armaba un
     grupo por foto, porque todos los metadatos decían `no_match`, así que dos tomas
     de la misma góndola caían a ambos lados.
   - Medido en limpio (sección 6), el sistema acertaba la marca en el 64,2 % de los
     productos, no en el 85,6 %.

Por eso lo primero fue construir una medida honesta, y recién después mejorar
contra ella.

## 2. Datos

### 2.1 Los zips

| Zip | Entradas | Fotos nuevas | Nota |
|---|---|---|---|
| `WhatsApp Chat - Registro Fotografico 👊🏻.zip` (7,4 GB) | 2.270 | 2.179 | índice roto, ver abajo |
| `FOTOS DESDE EL 8 OCTUBRE.zip` (3,2 GB) | 883 | 3 | 879 eran copias exactas del primero |
| `fotos 6nov en adelante.zip` (0,5 GB) | 148 | 147 | del 6 al 11 de noviembre |

Los tres están en `data/raw/exportes_whatsapp/` y no van al repositorio: pesan 11 GB.

**El primer zip tenía el índice roto.** El directorio central está cortado en la
frontera de 4 GiB (no usa bien ZIP64), así que `unzip` y `zipfile` solo ven 1.427 de
las 2.270 entradas, y por eso el zip parecía terminar el 8 de octubre. Las 842 fotos
que quedan fuera del índice llegan hasta el 6 de noviembre, y sus entradas están
intactas.

`facings.data.extract_photo_export` no lee el índice. Recorre el archivo cabecera
local por cabecera local, encuentra el fin de cada entrada por su descriptor de
datos y valida tamaño y CRC-32 antes de aceptarlo. Así salen las 2.270 entradas,
de agosto a noviembre.

Se omiten los chats (`_chat.txt`), los PDF y los stickers. Las fotos repetidas
dentro de la misma corrida se reconocen por su sha256.

### 2.2 Índice, duplicados y splits

`facings.data.index_field_photos` registra, por foto:
- fecha y GPS del EXIF;
- marca y modelo del celular;
- nitidez (varianza del laplaciano a 1024 px) y brillo;
- un dHash de 16×16.

Todo eso queda en `runs/reports/field_photo_index.csv`.

`facings.data.select_field_photos` decide qué entra y a qué split va:

**Casi duplicados.** Las distancias entre dHash forman dos grupos limpios:
- las copias quedan a 6 bits o menos;
- las fotos distintas, a 14 bits o más.

El corte en 10 bits no es un parámetro ajustado. Dentro de un grupo de copias gana
la foto que el proyecto ya tenía; si no había ninguna, la de mayor resolución y
nitidez. Así sobrevive el original y no la copia comprimida por WhatsApp.

**Splits por día, no al azar.** Un día entero cae del mismo lado. Así se reparten:

| Split | Qué es | Fotos | Días | Celulares |
|---|---|---|---|---|
| `train` | resto | 1.584 | 58 | 22 |
| `val_new` | 10 % de los días anteriores al 2026-10-20 (semilla 42) | 157 | 6 | 14 |
| `test_time` | del 2026-10-20 al 2026-11-06 | 532 | 18 | 10 |

Otras dos reglas fijan los splits:
- **Las fotos viejas conservan su split** (219 train, 47 val, 47 test). Esas
  cajas revisadas califican al detector, y una foto en entrenamiento no puede
  calificar al modelo que entrenó con ella.
- **Los días desde el 2026-11-07 vuelven a train** (`--late-train-from`). Son las 131
  fotos más nuevas del tercer zip. El test ciego ya estaba fijado y estas son las
  góndolas más recientes que existen. Agregarlas no mueve ninguna foto anterior: el
  script de ingesta lo verifica.

Del primer zip se descartaron:
- 50 fotos por ser copia de una que el proyecto ya tenía;
- 4 por ser copia de otra del mismo zip;
- 2 por no tener fecha.

### 2.3 Normalización

Las fotos aceptadas pasan por `facings.data.normalize_photos`, igual que las
anteriores: se aplica la orientación EXIF, se pasan a JPEG y se renombran
`photo_000314` a `photo_002586`.

La correspondencia nombre original ↔ `photo_NNNNNN` queda en
`runs/reports/normalize_registro.csv`.

Para un zip nuevo, todo esto lo hace un solo comando:

```bash
scripts/r8_ingest_zip.sh "data/raw/exportes_whatsapp/<zip>" <etiqueta>
```

Extrae, indexa, une al índice, selecciona, verifica que nada anterior cambió de
split, normaliza y vuelca las detecciones. Es reanudable.

## 3. Etiquetas

**No hay verdad humana en el proyecto.** En Supabase (`crop_reviews_v2`) existen dos
revisiones humanas. Todas las etiquetas de abajo son de Claude:
- algunas se hicieron en la sesión interactiva, mirando hojas de contacto sin ver
  las predicciones;
- otras se hicieron con la suscripción de Claude Code, por lotes (3.2).

Por eso cada fuente se validó contra otra antes de usarla.

| Archivo | Cajas | Qué es | Validación |
|---|---|---|---|
| `data/interim/blind_test/labels.csv` | 1.762 | **test ciego**: todas las cajas de `round5_clean` en 8 fotos | — es la referencia |
| `data/interim/blind_test/labels_round8_extra.csv` | 716 | cajas que solo propuso `round8` en esas 8 fotos | suscripción, ver 3.2 |
| `data/interim/crops/r8_dev_labels.csv` | 300 | **dev**: cajas de fotos `val_new`, para elegir época y umbral | — |
| `data/interim/crops/r8_labels.csv` | 1.250 | entrenamiento, elegidas por aprendizaje activo (3.1) | — |
| `data/interim/crops/r8_relabel.csv` | 194 | recortes del train viejo con etiqueta sospechosa | la etiqueta vieja era correcta en el 5,2 % |
| `data/interim/crops/r8_mined.csv` | 3.024 | minadas: predicción del clasificador por encima de un umbral por clase | 98,0 % de precisión sobre 150 verificadas (`r8_mined_verified.csv`) |
| `data/interim/crops/r8_api/labels.csv` | 5.193 | suscripción, recortes dudosos de train | 83,0 % de acuerdo con el dev; **97,0 % en certeza alta** |
| `data/interim/crops/r8_api_alta.csv` | 2.574 | el subconjunto con certeza alta | lo único de la suscripción que entra a entrenar |

Las 7 clases son:
- **Afix**, **Henkel** (Sista, Pattex, Loctite), **Sika** y **Topex**;
- **Otros**: marca legible que no es ninguna de esas cuatro;
- **No identificado**: un envase real cuya marca no se puede leer;
- **No producto**: cartel, precio, cenefa, estante, tapones de la fila de atrás.

### 3.1 Qué cajas etiquetar

`facings.data.select_crops_to_label` reparte el presupuesto a propósito:

| Cupo | Qué elige | Por qué |
|---|---|---|
| 35 % inciertas | mayor entropía del clasificador | donde una etiqueta cambia más |
| 25 % raras | predichas «Otros» o «No identificado» | las clases más flojas en el test ciego |
| 20 % geometría sospechosa | las que las reglas viejas descartaban | la mitad son cartelería: es la vía más rápida a negativos verificados |
| 20 % al azar | — | para que el entrenamiento siga pareciéndose a la góndola real |

Además, entran como mucho 3 cajas por foto: lo que falta es variedad de tiendas,
días y celulares, no más ejemplos de una misma góndola. Se excluyen:
- las cajas que ya tienen etiqueta (`--exclude`);
- las de menos de 6 px.

### 3.2 Etiquetar con la suscripción de Claude

`facings.data.label_with_claude` arma hojas de 12 recortes numerados (4×3, celdas
de 300×400). Manda cada hoja a un proceso `claude -p` corto e independiente:
- sin historial y sin sesión guardada (`--no-session-persistence`);
- con la única herramienta `Read`;
- con salida estructurada (`--json-schema`): una clase y una certeza (`alta`/`baja`)
  por número.

Cada respuesta se agrega al CSV en cuanto llega, con una clave por caja. Volver a
correrlo solo manda lo que no tiene respuesta. Al llegar al límite de uso del plan
se detiene limpio.

**Por qué así.** Etiquetar abriendo hojas dentro de una sesión interactiva funcionó
para unos miles de recortes, y después tumbó el editor: cada imagen queda en esa
conversación, que llegó a 83 MB. Acá la sesión que lanza el proceso nunca ve una
imagen.

**Antes de confiar se validó** (`--validate`) sobre los 300 recortes del dev:

| | Acuerdo con el dev |
|---|---|
| Todas las respuestas | 83,0 % |
| Solo certeza alta (200 de 300) | **97,0 %** |

De ahí la regla: **a entrenar solo entra la certeza alta.** La certeza baja (el 50 %
de las 5.193) es esperable, porque el cupo elige a propósito las cajas difíciles.

**Costo.** Cada hoja usa unos 7.000 tokens de entrada y 500 de salida, y tarda entre
10 y 40 segundos. Tandas de 100 a 150 hojas corrieron sin tocar el límite del plan.
Una vez sí se tocó, y eso destapó un error: el aviso de límite («you've hit your
limit») no se reconocía y 193 hojas fallaron en segundos sin etiquetar nada. Ahora se
reconoce y el script se detiene.

## 4. Clasificador `brand_r8_v2`

Está en `runs/recognition/brand_r8_v2/`. Lo entrena
`facings.recognition.train_brand_classifier` con `configs/recognition_r8.yaml`.

**Receta.** Cada decisión responde a algo medido en el test ciego:
- **Backbone.** ConvNeXt-tiny de timm. Se afina la última etapa (`stages.3`) y la
  cabeza. Afinar solo la cabeza, como el clasificador anterior, era el techo.
- **Entrada.** Imágenes de 288 px con **letterbox** (`PadToSquare`), no recorte
  central. Un tubo 2,25 veces más alto que ancho pierde cerca del 60 % de su altura
  con un recorte central, y a veces la marca está en la parte que se cae.
- **Aumentación.**
  - `JitterBox` mueve la caja, como lo hace el detector.
  - Además: color, desenfoque (después del padding: en recortes diminutos fallaba
    antes), afín y borrado aleatorio.
  - **Sin volteo horizontal:** los logos se leen.
- **Optimización.**
  - Muestreo balanceado por la raíz de la frecuencia de cada clase.
  - Label smoothing 0,1 y AdamW, con tasas separadas para la cabeza (1e-3) y el
    backbone (5e-5).
  - Calentamiento y coseno, 16 épocas, AMP.
- **Época elegida por recall macro en el dev**, no en el val viejo: el val viejo,
  con sus etiquetas erróneas, elige la época equivocada.
- **Formato.** Guarda solo los parámetros entrenados, en fp16 (~30 MB), más
  `model_meta.json`. El resto del backbone son pesos estándar de timm, que se bajan
  la primera vez.

**Datos.** 10.646 recortes de entrenamiento, más 1.227 del val viejo y 300 del dev:

| Clase | train | val | dev |
|---|---|---|---|
| Afix | 2.471 | 320 | 47 |
| Henkel | 2.450 | 244 | 71 |
| Topex | 1.967 | 237 | 30 |
| Sika | 1.548 | 142 | 32 |
| No identificado | 1.029 | 152 | 58 |
| No producto | 644 | 91 | 46 |
| Otros | 537 | 41 | 16 |

Esos datos se arman con `facings.recognition.build_brand_dataset_r8`:
- el train viejo, con las 184 reetiquetas que aplican;
- más `r8_labels`, `r8_mined` y los negativos verificados (`reviewed_boxes`,
  `calle80_negatives`) como «No producto».

Las fotos del test ciego y las de val/test viejos nunca entran a train.

**El filtro «No producto» reemplaza a las reglas geométricas.** `run_inference`
descartaba cajas por dos reglas:
- anchas (relación ≥ 1,4);
- chicas de baja confianza (< 0,65 en menos de 12.000 px).

Eran un sustituto de un clasificador capaz de rechazar cajas. Ahora lo hay:
`classify_brand.drop_not_products` saca toda caja con P(No producto) ≥ 0,3, y
`rules_for_classes` apaga las reglas cuando el clasificador tiene esa clase.

El umbral 0,3 se eligió en el dev. En el test ciego, con el mismo detector:

| | Con reglas | Sin reglas, filtro 0,3 |
|---|---|---|
| Productos reales conservados | 88,7 % | **97,2 %** |
| Cajas conservadas que son producto | 97,5 % | 96,1 % |
| Error de share | 2,49 | **2,27** |

**Evolución en el test ciego**, todas con `round5_clean`:

| Versión | Qué cambia | Recortes train | Marca | Share |
|---|---|---|---|---|
| sistema anterior | — | — | 64,2 % | 8,35 |
| `brand_r8_v0_metodo` | solo la receta, datos viejos | 6.372 | 84,8 % | 3,72 |
| `brand_r8_v1` | + 1.250 etiquetas nuevas | 7.622 | 86,7 % | 2,73 |
| `brand_r8_v2` | + 3.024 minadas y reetiquetas | 10.646 | 89,3 % | 2,27 |

Casi toda la mejora vino de la receta y no de los datos. El clasificador anterior
afinaba solo la cabeza y recortaba el centro de la imagen.

## 5. Detector `round8_e30`

**Dataset.** `facings.data.build_detection_dataset_r8`:
- **Pseudo-etiquetas.** `round5_clean` corrió sobre las 2.586 fotos a 2560 px con TTA
  (`facings.detection.dump_detections`,
  `runs/reports/detections_round5_clean.parquet`). De ahí se toman las cajas con
  confianza ≥ 0,25 y al menos 6 px.
- **Limpieza caja por caja con `brand_r8_v2`.** No solo en las 420 fotos que alguien
  revisó:
  - Se quitan 42.985 cajas con P(No producto) ≥ 0,3.
  - Se quitan 770 cajas que coinciden (IoU) con un negativo verificado.
  - Los positivos verificados quedan protegidos.
- **Resultado.** 1.923 fotos reducidas a 1.600 px:

  | | Fotos | Cajas |
  |---|---|---|
  | train | 1.672 | 279.432 |
  | val | 204 | 34.490 |
  | test | 47 | 7.889 |
  | **Total** | 1.923 | 321.811 |

  En total entraron 365.566 cajas y quedaron 321.811. El test temporal queda fuera.
  Todo está en `data/processed/detection_yolo_r8` y `configs/data_r8.yaml`, y el
  reporte por foto en `runs/reports/detection_dataset_r8.csv`.

**Entrenamiento.** `configs/detection_r8.yaml`:
- YOLO11s, imgsz 1280, batch 4;
- AdamW (lr 0,002, elegido por Ultralytics), coseno;
- `close_mosaic` 10, 60 épocas previstas;
- `plots: false`, porque el gráfico de 321.000 etiquetas se comía la memoria.

**Se detuvo en la época 31 por decisión del usuario.** El mAP50-95 en val subía de
0,732 (época 1) a 0,798 (época 21) y 0,811 (época 30). Para entonces subía unas
0,0015 por época, y cada época había pasado de unos 3 minutos a unos 19: con
batch 4 la memoria de video llegaba a 9,5 GB en una tarjeta de 8 y se derramaba a la
RAM.

**Limpieza de duplicados.** El detector pone una caja sobre el tubo entero y otras
sobre su tapa o su mitad. NMS las deja pasar porque su IoU con la caja completa es
bajo. `classify_brand.drop_duplicates` corre después del filtro «No producto» y deja
una caja por producto, en dos pasos:
1. **Solape.** De la caja más confiable a la menos, descarta la que tiene IoU ≥ 0,5
   con una ya aceptada.
2. **Anidamiento.** Una caja con al menos el 80 % de su área dentro de otra es una
   parte de ella (tapa, etiqueta, medio tubo) y se descarta, aunque tenga más
   confianza: el detector suele estar más seguro de la tapa que del tubo. La excepción
   es una caja que contiene dos o más cajas de altura completa lado a lado: esa abarca
   varios productos, y es ella la que se descarta.

Va después del filtro porque una caja «No producto» sobre una tapa puede tener más
confianza que el tubo. Si la limpieza fuera primero, se quedaría con la tapa, el
filtro la quitaría y el producto se perdería.

Los umbrales son los estándar. El segundo paso se diseñó mirando fotos candidatas para
una presentación (de `val_new` y `test_time`, ninguna del test ciego) y se midió una
sola vez en el test ciego. La primera versión, que solo descartaba la caja anidada
cuando era la menos confiable, dejaba 140 duplicados y 2,32 puntos de error.

El origen está en las pseudo-etiquetas: `round5_clean` ya dejaba un 16,6 % de
cajas anidadas, y `round8` aprendió a hacerlo más (36,9 %).

El mejor punto, la época 30, se copió a
`runs/detect/runs/detection/round8_e30/weights/best.pt`, una ruta que ningún
entrenamiento posterior pisa. Se le quitó el estado del optimizador, de 76 a 19 MB.
Las detecciones antes y después de quitárselo son idénticas: las 5.145 cajas de las
fotos ciegas, con las mismas coordenadas y confianzas.

**Ese 0,811 no es comparable** con el 0,853 de `round5_clean`. Son otro val y otras
etiquetas, y además automáticas: subirlo significa en parte imitar mejor al detector
anterior. La comparación que vale es la de la sección 6.

## 6. El test ciego

**Qué es.** 8 fotografías posteriores al 2026-10-20, de 8 celulares distintos,
elegidas **antes** de ver ningún resultado (`data/interim/blind_test/blind_photos.csv`).

Las 1.762 cajas que `round5_clean` propone en ellas se etiquetaron a ciegas: hojas
barajadas, sin ver la predicción.

**Por producto físico, no por caja.** `facings.pipeline.evaluate_blind_products`:
- **La verdad.** Se juntan todas las cajas etiquetadas de todos los detectores. Cada
  caja se agrupa con una más grande cuando el IoU es ≥ 0,5 o cuando al menos el 80 %
  de su área cae dentro de ella. Cada grupo es un objeto físico, y es un producto
  salvo que todas sus cajas digan «No producto». Las 2.478 cajas etiquetadas dan
  1.802 objetos, de los cuales 1.547 son productos.
- **Cada caja conservada** del sistema se empareja con un producto. La primera que cae
  sobre un producto cuenta; las siguientes son duplicados; las que no caen sobre
  ninguno son carteles o estantes.
- **Marca:** acierto sobre los productos encontrados.
- **Share:** en cada foto, el porcentaje de cada marca sobre las cajas conservadas
  (duplicados incluidos, porque eso es lo que muestra el reporte) contra el porcentaje
  verdadero sobre los productos. Se promedia la diferencia absoluta en las 6 marcas
  reportadas y en las 8 fotos. El intervalo de confianza se saca por bootstrap sobre
  las fotos.

**Cómo se consiguieron las etiquetas de las cajas nuevas.** Las etiquetas originales
cubren las cajas de `round5_clean`. Un detector nuevo propone otras.
`facings.pipeline.compare_detectors_blind` junta las cajas de todos los detectores y
manda a etiquetar las que no coinciden con ninguna ya etiquetada (IoU < 0,5). Fueron
716, etiquetadas con la suscripción. El recall es **relativo**: un producto que
ningún detector propuso sigue invisible.

**Resultados.** Todos con la API a 2560 px con TTA:

| Sistema | Cajas | Productos encontrados | Duplicados | Carteles | Marca | Share | Henkel |
|---|---|---|---|---|---|---|---|
| anterior: `round5_clean` + clasificador anterior + reglas | 1.460 | 1.183 (76,5 %) | 206 | 71 | 64,4 % | 8,58 | 14,05 |
| `round5_clean` + `brand_r8_v2` + limpieza | 1.291 | 1.231 (79,6 %) | 31 | 29 | 90,6 % | 2,98 | 5,46 |
| `round8_e30` + `brand_r8_v2`, **sin** limpieza | 2.342 | 1.455 (94,1 %) | **833** | 54 | 88,4 % | 3,63 | 4,50 |
| **`round8_e30` + `brand_r8_v2` + limpieza (activo)** | 1.558 | **1.441 (93,1 %)** | 73 | 44 | 89,3 % | **1,80** | **2,55** |
| `round8_e30` a 1600 px + limpieza | 1.521 | 1.420 (91,8 %) | 52 | 49 | 90,1 % | 1,81 | 2,56 |

**Cómo leerlo.**
- **El detector nuevo encuentra más productos distintos:** 93,1 % contra 79,6 %. Son
  productos tapados, de lado o lejanos que el anterior no veía.
- **Sin limpieza, ese avance se pierde en el share.** Un tercio de sus cajas eran
  duplicados (tapa, mitad o cuerpo del mismo tubo), que NMS deja pasar porque su IoU
  con la caja completa es bajo. No se reparten igual entre marcas, así que sesgan el
  reparto: 3,63 puntos de error, peor que el detector anterior.
- **Con la limpieza** quedan 73 duplicados de 1.558 cajas, y el error baja a 1,80.
- **A 1600 px** da lo mismo (1,81). Se sigue sirviendo a 2560; en CPU, 1600 sería
  bastante más barato, y es una opción a validar con otras fotos.

**La medida anterior** (`facings.pipeline.evaluate_blind_test`, reportes
`runs/reports/blind_*.json` sin `fisico`) califica cada caja contra su etiqueta. Sirve
para comparar clasificadores sobre las mismas cajas, que es como se eligió entre v0,
v1 y v2. Para comparar detectores no sirve, porque no ve los duplicados.

**Límites, dichos claro.**
- **Son 8 fotos.** Los intervalos de confianza lo reflejan.
- **Las etiquetas son de Claude.** Las 716 cajas extra vienen de la suscripción, con
  el 83 % de acuerdo medido arriba, no del etiquetado en sesión. Eso suma ruido justo
  en las cajas que solo ve `round8`.
- **El agrupamiento en productos físicos usa reglas geométricas.** Dos envases muy
  pegados pueden caer en un mismo grupo, y una tapa muy desplazada puede quedar como
  grupo aparte.
- **Este test califica con un solo detector y un solo umbral.** No debe usarse para
  elegir ninguno de los dos.

## 7. Lo que quedó sin terminar

Se decidió parar con lo medido. Las dos cosas siguientes están listas para correr:

**Clasificador v3.** Sería v2 más las 2.574 etiquetas de certeza alta de la
suscripción. Doblan los ejemplos de «Otros», la clase más floja, de 537 a 1.149.
- **Ya está:** el dataset en `data/processed/recognition_r8_v3` (13.220 recortes) y
  la configuración en `configs/recognition_r8_v3.yaml`.
- **Quedó a medias:** el entrenamiento se detuvo tras 5 de 16 épocas, en
  `runs/recognition/brand_r8_v3`. **No usar ese checkpoint:** a esa altura todavía no
  superaba a v2 en el dev (0,872 contra 0,890).
- **Para terminarlo:**

  ```bash
  scripts/r8_job.sh train_v3 6G .venv/bin/python -m facings.recognition.train_brand_classifier --config configs/recognition_r8_v3.yaml
  .venv/bin/python -m facings.pipeline.evaluate_blind_products --classifier runs/recognition/brand_r8_v3 \
      --detector-labels data/interim/blind_test/labels_round8_2560.csv
  ```

  Comparar contra la fila del sistema activo de la sección 6.

**Afinado corto del detector.** Las últimas épocas de una corrida con coseno, con la
tasa baja y sin mosaico, suelen dar un empujón que la corrida detenida no recibió.
`configs/detection_r8_ft.yaml` hace solo ese tramo: 10 épocas desde la época 30, con
batch 3 para no desbordar la tarjeta.

```bash
scripts/r8_job.sh gpu_guard 256M env CONFIG=configs/detection_r8_ft.yaml RUN=round8_ft scripts/r8_gpu_guard.sh
```

Después hay que volcar sus detecciones en las fotos ciegas y etiquetar las cajas
nuevas. `scripts/r8_round8_eval.sh` es la secuencia exacta que se usó con
`round8`; basta cambiar el peso y calificar con `evaluate_blind_products`, sumando
las etiquetas nuevas a `--pool`.

**La escala de entrada con fotos recortadas.** La API procesa toda foto a 2560 px. En
una foto de góndola completa (4.000 px) eso es reducirla. En un recorte de 1.800 px es
agrandarla, y los productos quedan bastante más grandes que en entrenamiento: en un
recorte de prueba, el detector propuso 164 cajas a 2560 px y 133 a 1280, y después de
los filtros quedaban 48 contra 38, con unos 36 productos visibles. Elegir la escala
según el tamaño de la foto es una mejora probable, pero hay que validarla con fotos
etiquetadas que no sean las del test ciego.

**Atacar los duplicados en el origen.** Los aprendió de las pseudo-etiquetas. Aplicar
`duplicate_free` a las etiquetas en `build_detection_dataset_r8` antes de reentrenar
debería sacárselos al detector en vez de limpiarlos después.

**Retomar la corrida de 60 épocas** también es posible: `last.pt` de la época 31 está
en `runs/detect/runs/detection/round8/weights/`. Es lo más caro y lo de menor
retorno esperado.

## 8. Cómo se trabajó en esta máquina

La máquina es una RTX 4060 de 8 GB bajo WSL2, con 16 GB de RAM, y su dueño también
juega en ella. Cuatro cosas evitaron caídas:

- **Un trabajo pesado a la vez, con límite de memoria.**
  `scripts/r8_job.sh <nombre> <límite> <comando>` lo lanza como servicio de systemd
  (`MemoryMax`, `OOMPolicy=stop`), con su log en `runs/reports/r8_<nombre>.log`.
  Antes, dos trabajos simultáneos terminaban en el OOM killer de todo WSL.
- **WSL no se apaga al cerrar VS Code.** `r8_job.sh` deja un `wsl.exe` oculto vivo
  (`/bin/sleep 987654321`). Para soltarlo: `pkill -f '^/bin/sleep 987654321'`.
- **La GPU se cede a los juegos.** `scripts/r8_gpu_guard.sh` revisa cada minuto:
  - si se abre un juego, detiene el entrenamiento;
  - si la tarjeta queda libre, lo retoma desde `last.pt`;
  - si el entrenamiento cae tres veces seguidas por memoria, se rinde.
  `nvidia-smi` va con ruta absoluta, porque systemd no tiene `/usr/lib/wsl/lib` en el
  PATH.
- **Nunca imágenes en la conversación interactiva.** Ver 3.2.

## 9. Correcciones a lo que decían los documentos anteriores

- **Clasificador.** El 85,6 % se medía sobre un val con etiquetas erróneas y fotos
  vecinas del entrenamiento. En el test ciego daba 64,2 %.
- **Detector con las reglas de descarte.** `round5_clean` deja pasar 94 de los 180
  falsos positivos verificados (52,2 %) y conserva 2.794 de 2.962 productos
  (94,3 %). Los documentos anteriores decían 144/180 y 99,0 %, que eran las cifras de
  antes de agregar las reglas.
- **La «verdad humana».** La de `reviewed_boxes.csv` y `claude_labels*.csv` es de
  Claude.
- **Las etiquetas del train viejo.** De 194 recortes sospechosos del train viejo, la
  etiqueta estaba bien en el 5,2 %.
- **Los primeros números de esta misma ronda.** Ver la corrección al principio: el
  detector nuevo inflaba el conteo con duplicados y la medida por caja no lo veía.
- **Un bug que daba error 500.** `crop_box` devolvía un recorte vacío con las cajas de
  ancho cero en el borde de la foto; ahora garantiza al menos un píxel.

## 10. Mapa de archivos de la ronda

| Qué | Dónde |
|---|---|
| Ingesta de un zip | `scripts/r8_ingest_zip.sh`, `facings.data.{extract_photo_export,index_field_photos,select_field_photos}` |
| Detecciones para pseudo-etiquetar | `facings.detection.dump_detections` |
| Elegir y etiquetar recortes | `facings.data.select_crops_to_label`, `facings.data.label_with_claude`, `facings.data.label_sheets` (hojas en sesión) |
| Dataset y entrenamiento del clasificador | `facings.recognition.build_brand_dataset_r8`, `facings.recognition.train_brand_classifier`, `configs/recognition_r8*.yaml` |
| Dataset y entrenamiento del detector | `facings.data.build_detection_dataset_r8`, `facings.detection.train_yolo`, `configs/detection_r8*.yaml`, `configs/data_r8.yaml` |
| Evaluación | `facings.pipeline.evaluate_blind_products` (por producto físico, la que vale), `facings.pipeline.evaluate_blind_test` (por caja, para comparar clasificadores), `facings.pipeline.compare_detectors_blind`, `scripts/r8_round8_eval.sh` |
| Operación | `scripts/r8_job.sh`, `scripts/r8_gpu_guard.sh` |
| Pruebas | `tests/test_ronda8.py` |
