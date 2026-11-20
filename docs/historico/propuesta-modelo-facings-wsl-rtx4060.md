# Propuesta tecnica para deteccion de facings y reconocimiento de SKU

## 1. Lectura critica del reporte y de la foto de referencia

El documento `investigacion-inicial.md` acierta en varios puntos importantes: el problema real no es solo detectar objetos, sino convertir una foto de gondola en metricas comerciales: conteo de frentes, share-of-shelf, agotados, cumplimiento de planograma e historico por tienda. Tambien acierta al recomendar transfer learning, anotacion iterativa y un flujo con bounding boxes antes que segmentacion pesada.

Sin embargo, para la foto de ejemplo, la solucion no deberia ser simplemente "entrenar YOLOv8 por SKU". La imagen muestra un caso mas dificil:

- Hay muchos productos pequenos y repetidos, especialmente cartuchos/tubos verticales.
- Varias presentaciones son visualmente muy parecidas: Afix verde/morado, Topex, Sista, Sika, Loctite, etc.
- Hay productos dentro de bandejas/cajas expositoras; a veces el facing visible es el producto, otras veces la bandeja tapa parte del producto.
- Hay promociones amarillas que ocultan el empaque real y pueden confundirse con producto.
- Los labels de precio, codigos y pictogramas de seguridad generan falsos positivos.
- Hay perspectiva, desenfoque leve, reflejos, baja resolucion efectiva por SKU y oclusiones parciales.
- El conteo de facings puede exigir distinguir entre "unidad visible", "empaque expositor" y "bloque promocional".

Por eso, la arquitectura recomendada debe estar pensada para escenas densas y reconocimiento fino, no solo para una demo facil.

## 2. Decision de modelo recomendada

La opcion que considero mas viable para que funcione en campo es un pipeline de dos etapas:

1. Detector de facings/productos visibles.
2. Reconocedor fino de SKU basado en embeddings contra una galeria de referencias.

La deteccion debe encontrar cada frente visible, pero el reconocimiento exacto del SKU no deberia depender unicamente de la cabeza de clasificacion del detector. En esta categoria, muchos SKUs comparten forma, color y posicion; ademas se agregaran nuevos productos con el tiempo. Un clasificador cerrado dentro de YOLO se vuelve fragil cuando aparecen SKUs nuevos, packagings renovados o pocas muestras por clase.

### Modelo base para deteccion

Recomendacion principal:

**YOLOv8/YOLO11 o RT-DETR pequeno/mediano, entrenado inicialmente como detector de facings por superclase, no por SKU.**

Clases iniciales sugeridas:

- `product_facing`: unidad o empaque frontal identificable.
- `tray_or_box`: bandeja/exhibidor que agrupa productos y puede taparlos.
- `promo_occluder`: material promocional que tapa productos, como los stickers amarillos.
- `empty_slot`: espacio potencialmente vacio, solo si se quieren detectar agotados desde imagen sin planograma.
- `shelf_edge`: opcional, si se necesita separar niveles de estante.

Para el primer repositorio local, empezaria con **YOLO11m o YOLOv8m** si la RTX 4060 tiene 8 GB de VRAM. Si la memoria queda corta, bajar a `yolo11s/yolov8s`. No arrancaria con nano salvo que el objetivo sea solo prototipo visual; en esta foto hay objetos pequenos y densos, y el modelo demasiado chico puede perder facings o fusionar productos contiguos.

### Modelo para reconocimiento de SKU

Recomendacion principal:

**Modelo de embeddings con backbone ConvNeXt-Tiny, EfficientNetV2-S o MobileNetV3-Large, entrenado con supervised contrastive/triplet loss, y busqueda FAISS contra una galeria de packshots y crops reales.**

Flujo:

1. El detector propone cajas de facings.
2. Cada crop se normaliza y pasa por el modelo de embeddings.
3. El embedding se compara contra una galeria por SKU.
4. Se devuelve Top-1, Top-3 y score de confianza.
5. Si el score es bajo, se marca como `unknown` o `needs_review`.

Esta estrategia es mejor para pocos datos porque permite incorporar nuevos SKUs agregando imagenes de referencia a la galeria, sin reentrenar todo el detector cada vez. Tambien permite que el sistema diga "no estoy seguro", algo clave para auditorias.

## 3. Por que no elegir solo YOLO SKU-level

Entrenar un detector con una clase por SKU parece mas simple, pero en la practica es riesgoso para este caso:

- Necesita muchas cajas por SKU, no solo muchas fotos.
- Si hay 80 SKUs, el dataset queda muy desbalanceado.
- Las variantes parecidas se confunden cuando cada producto ocupa pocos pixeles.
- Los cambios de empaque obligan a reentrenar la cabeza de deteccion.
- Los productos tapados por bandejas o promociones rompen la clasificacion.
- Nuevos SKUs no pueden agregarse de forma natural.

YOLO SKU-level puede usarse como baseline o como segunda fase cuando haya mucho dataset, pero no deberia ser la arquitectura central inicial.

## 4. Diseno del repositorio local en WSL

Estructura recomendada:

```text
facings-ai/
  README.md
  pyproject.toml
  .env.example
  configs/
    detection_yolo11m.yaml
    recognition_convnext_tiny.yaml
    data.yaml
  data/
    raw/
      photos/
      packshots/
    interim/
      crops/
      cvat_exports/
    processed/
      detection_yolo/
      recognition/
      gallery/
    splits/
      train.txt
      val.txt
      test.txt
  notebooks/
    01_explore_images.ipynb
    02_error_analysis.ipynb
  src/
    facings/
      data/
        convert_cvat_to_yolo.py
        build_splits.py
        crop_detections.py
        build_gallery.py
      detection/
        train_yolo.py
        predict_yolo.py
        export_onnx.py
      recognition/
        train_embeddings.py
        index_faiss.py
        classify_crop.py
      shelves/
        shelf_rows.py
        facing_counts.py
        planogram_match.py
      app/
        api.py
        dashboard.py
  runs/
    detection/
    recognition/
  tests/
```

El repositorio deberia usar PyTorch, Ultralytics para el detector, OpenCV para preprocesamiento, FAISS para busqueda de embeddings, pandas/duckdb para analitica local y MLflow o Weights & Biases para trazabilidad de experimentos.

## 5. Ambiente Windows + WSL

Recomendacion de instalacion:

- Windows 11 actualizado.
- Driver NVIDIA instalado en Windows, no dentro de WSL.
- WSL2 con Ubuntu 22.04 o 24.04.
- Python 3.11.
- CUDA disponible desde PyTorch para WSL.
- Datos dentro del filesystem Linux, por ejemplo `/home/usuario/facings-ai/data`, no en `/mnt/c/...`, para evitar lentitud de I/O.

Comandos base aproximados:

```bash
mkdir facings-ai
cd facings-ai
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install ultralytics opencv-python pandas numpy scikit-learn matplotlib tqdm
pip install faiss-cpu albumentations timm pytorch-metric-learning
pip install fastapi uvicorn streamlit duckdb mlflow
```

Si se quiere entrenar FAISS en GPU, puede complicarse mas en Windows/WSL; para el volumen inicial, `faiss-cpu` es suficiente. El cuello de botella sera el entrenamiento, no la busqueda de vecinos.

## 6. Dataset necesario

### Imagenes reales de gondola

Minimo viable:

- 150 a 300 fotos reales para un primer modelo serio.
- 30 a 50 fotos separadas como test, nunca vistas durante entrenamiento.
- Captura en varias tiendas, celulares, distancias, iluminaciones y angulos.
- Fotos completas de gondola y tambien fotos por tramo mas cercano.

Ideal fase 1:

- 500 a 1.000 fotos reales.
- 20.000 a 80.000 cajas anotadas.
- Al menos 20 a 50 ejemplos por SKU frecuente para reconocimiento.

### Packshots y referencias

Por cada SKU:

- 1 a 5 packshots limpios.
- 5 a 20 crops reales desde gondola.
- Metadata: marca, linea, SKU, presentacion, color dominante, familia, codigo interno.

Los packshots solos no alcanzan, porque la foto real tiene perspectiva, baja resolucion, brillos y oclusion. Deben servir como galeria inicial, no como unico entrenamiento.

## 7. Anotacion recomendada

Para deteccion:

- Anotar cada facing visible con bounding box ajustada.
- Si una promocion tapa el producto pero aun se puede contar el frente, anotar el producto y marcar atributo `occluded=true`.
- Anotar bandejas o cajas expositoras como `tray_or_box`.
- Anotar stickers promocionales grandes como `promo_occluder`.
- No mezclar cajas de precio con productos.

Para reconocimiento:

- A cada crop se le asigna `sku_id`.
- Mantener jerarquia: marca > linea > SKU > presentacion.
- Incluir clase `unknown` para productos que no pertenecen al catalogo objetivo.

Herramienta recomendada: CVAT local o CVAT en Docker. Exportar en COCO y convertir a YOLO. COCO preserva mejor metadata; YOLO es comodo para entrenamiento.

## 8. Entrenamiento propuesto

### Fase A: detector de facings

Entrenar YOLO con imagenes de alta resolucion:

- Modelo: `yolo11m.pt` o `yolov8m.pt`.
- Imagen: `imgsz=1280` como punto de partida.
- Batch RTX 4060 8 GB: probablemente `batch=4` o `batch=6`.
- Epochs: 80 a 150 con early stopping.
- Augmentations: brillo, contraste, blur leve, perspectiva leve, mosaic moderado, copy-paste con cuidado.
- No exagerar rotaciones: la gondola tiene geometria horizontal y productos verticales.

Metricas:

- mAP@50 y mAP@50:95 para `product_facing`.
- Recall de facings, porque perder productos afecta conteos.
- Error absoluto medio de conteo por foto.
- Error por fila/estante.

Objetivo fase 1:

- Recall de facings > 90% en fotos similares.
- Error de conteo total por foto < 10%.
- Deteccion robusta de productos pequenos, aunque el SKU final todavia tenga errores.

### Fase B: modelo de embeddings SKU

Entrenar sobre crops:

- Backbone recomendado: ConvNeXt-Tiny o EfficientNetV2-S si la RTX 4060 lo soporta bien; MobileNetV3-Large si se prioriza velocidad.
- Input: 224x224 o 256x256.
- Loss: supervised contrastive o triplet loss con hard negative mining.
- Batch: 64 a 128 si entra en VRAM; si no, 32.
- Epochs: 30 a 80.
- Galeria FAISS: embeddings de packshots y crops reales validados.

Metricas:

- Top-1 y Top-3 por SKU.
- Accuracy por marca, linea y SKU.
- Tasa de `unknown` correcta.
- Matriz de confusion entre SKUs parecidos.

Objetivo fase 1:

- Top-3 alto, aunque Top-1 todavia requiera revision humana en SKUs visualmente cercanos.
- Umbral de confianza calibrado para no inventar SKU cuando el crop no es claro.

### Fase C: logica de estante y metricas

Despues del modelo visual:

- Detectar filas de estante por lineas horizontales o por clustering de coordenadas Y.
- Agrupar facings por fila.
- Consolidar conteos por SKU y marca.
- Calcular share-of-shelf por conteo y por area visible.
- Comparar contra planograma cuando exista.

Esta capa es importante porque corrige errores visuales: por ejemplo, una fila de Sista verde repetida permite suavizar predicciones aisladas raras.

## 9. Criterios de exito del primer modelo

No usaria como criterio principal "mAP alto" aislado. En retail, un modelo puede tener buen mAP y aun asi contar mal los frentes que importan. Para este proyecto, los criterios de exito deberian ser:

- Error de conteo total por foto menor a 10% en un test fijo.
- Error de conteo por marca menor a 15% en marcas frecuentes.
- Recall de facings mayor a 90% en productos visibles y no severamente ocluidos.
- Top-3 SKU accuracy mayor a 90% en crops claros de SKUs presentes en galeria.
- Capacidad de marcar `unknown` o baja confianza cuando el crop no permite identificar el SKU.
- Reporte por fila/estante consistente con revision humana.

El primer baseline experimental deberia comparar tres configuraciones:

1. YOLO small a 960 px.
2. YOLO medium a 1280 px.
3. YOLO medium a 1280 px con inferencia por tiles/recortes.

La decision final se toma por error de conteo y recall de facings pequenos, no solo por velocidad.

## 10. Estimacion de entrenamiento en RTX 4060

La RTX 4060 normalmente tiene 8 GB de VRAM en desktop; algunas laptops tambien tienen 8 GB, pero con menor potencia sostenida. Los tiempos reales dependeran de resolucion, batch, CPU, disco y cantidad de anotaciones. Para WSL, si los datos estan en `/home` y no en `/mnt/c`, el rendimiento deberia ser razonable.

Estimaciones practicas:

| Escenario | Dataset | Modelo | Configuracion | Tiempo aproximado |
|---|---:|---|---|---:|
| Prueba rapida | 100-150 fotos | YOLO small | 640-960 px, 50 epochs | 20-60 min |
| Baseline util | 300-500 fotos | YOLO medium | 1024-1280 px, 100 epochs | 2-6 h |
| Modelo fase 1 serio | 800-1.000 fotos | YOLO medium | 1280 px, 100-150 epochs | 6-14 h |
| Objetos muy pequenos | 1.000+ fotos | YOLO medium/large | 1536 px o tiling | 12-30 h |
| Embeddings SKU | 10k-50k crops | ConvNeXt/EfficientNet | 224 px, 30-80 epochs | 1-6 h |

Con una RTX 4060 de 8 GB, el mayor limite sera la memoria al entrenar a 1280 o 1536 px. Si la foto completa tiene muchos productos pequenos, entrenar a 640 px probablemente pierde detalle. Por eso prefiero:

- usar `imgsz=1280` para el detector;
- reducir batch antes que bajar resolucion;
- usar mixed precision (`amp=True`);
- considerar tiling/inferencia por recortes si los objetos pequenos quedan de menos de 20-30 pixeles de ancho.

En una laptop con RTX 4060, agregar 30% a 80% mas tiempo por limitacion termica.

## 11. Riesgos principales y mitigaciones

Riesgo 1: confundir SKUs parecidos.

Mitigacion: embeddings + FAISS + galeria de crops reales + Top-3 + umbral de incertidumbre.

Riesgo 2: perder productos pequenos por resolucion.

Mitigacion: entrenar a 1280, usar recortes por tramo de gondola, y evaluar tiling para inferencia.

Riesgo 3: contar bandejas como productos o productos como bandejas.

Mitigacion: clase `tray_or_box`, reglas por geometria y anotacion consistente.

Riesgo 4: promociones amarillas tapan el producto.

Mitigacion: clase `promo_occluder`, atributo `occluded`, conteo separado de "facing visible con SKU incierto".

Riesgo 5: dataset inicial insuficiente.

Mitigacion: active learning. Entrenar rapido, predecir nuevas fotos, corregir errores, reentrenar.

Riesgo 6: metricas bonitas pero conteos malos.

Mitigacion: evaluar no solo mAP, sino error de facings por foto, por marca y por fila.

## 12. Plan de trabajo recomendado

Semana 1:

- Crear repositorio WSL.
- Definir catalogo SKU y taxonomia.
- Montar CVAT.
- Anotar 50-100 fotos iniciales.
- Entrenar primer YOLO small/medium.

Semana 2:

- Corregir predicciones con modelo-en-el-bucle.
- Subir a 200-300 fotos anotadas.
- Crear galeria inicial de packshots y crops reales.
- Entrenar primer modelo de embeddings.

Semana 3:

- Evaluar en test fijo.
- Ajustar clases, resolucion y augmentations.
- Implementar conteo por fila y reporte por marca/SKU.
- Crear prototipo de inferencia local.

Semana 4:

- Active learning con errores reales.
- Reentrenar detector y embeddings.
- Exportar ONNX si se necesita demo rapida.
- Documentar metricas y limitaciones.

## 13. Recomendacion final

La arquitectura que mas probablemente funcionara para las fotos esperadas es:

**Detector YOLO medium a alta resolucion para encontrar facings + reconocedor de SKU por embeddings y FAISS + capa de reglas de estante para conteos y planograma.**

No es la opcion mas corta, pero si la mas robusta para este problema. Permite avanzar rapido con pocos datos, soporta nuevos SKUs, separa conteo de reconocimiento fino y evita depender de un clasificador cerrado que va a sufrir con empaques parecidos y productos parcialmente tapados.

Para una RTX 4060, el entrenamiento es viable localmente. Un baseline puede estar listo en horas, no dias. Un primer modelo serio con 500 a 1.000 fotos probablemente tomara entre una jornada de trabajo y una noche de entrenamiento, siempre que se controle la resolucion, el batch y el almacenamiento dentro de WSL.
