# Estado del arte: Detección e identificación de productos en estanterías

## Resumen Ejecutivo  
El monitoreo automático de estanterías en retail busca medir indicadores clave (participación de espacio en góndola, número de frentes visibles, roturas de stock, cumplimiento de planogramas, etc.). Modelos de visión por computador actuales combinan detección de objetos y reconocimiento fino de SKUs usando redes neuronales profundas. Estudios recientes (por ejemplo, Ou *et al.*, 2025) demuestran sistemas escalables con YOLOv8 para detección (mAP@50≈99.4%) y arquitecturas tipo Transformer para clasificación. Dado el tiempo limitado (demos en agosto) y pocos datos iniciales, se prioriza *transfer learning*, aprendizaje métrico y generación de datos sintéticos/augmentados. Se propone una estrategia de recopilación de imágenes de tienda con etiquetas jerárquicas (marca–línea–SKU–presentación) y metadata (tienda, fecha, tipo de exhibición), junto con el uso de packshots de los productos para enriquecer el conjunto de entrenamiento. El plan de implementación contempla fases encadenadas: recolección/anotación rápida de imágenes, entrenamiento de un modelo base (por ejemplo, YOLOv8 o RetinaNet) y ajustes por transferencia, evaluación con métricas retail (mAP, precisión de facings, score de cumplimiento de planograma, etc.) y despliegue en edge o nube con baja latencia. Este informe detalla estos componentes, comparando arquitecturas (Faster R-CNN, YOLO, DETR, Mask R-CNN) y técnicas de few-shot (protón-points, DINO/SimCLR), e incluye ejemplos visuales, tablas comparativas y un cronograma de trabajo.  

## Definición del problema y métricas de negocio  
Las principales tareas son identificar todos los **frentes de producto** en una foto de estantería y clasificarlos a nivel SKU. Cada producto en la imagen debe detectarse con un bounding box y asociarse a su marca y variante específica. Esto permite calcular métricas comerciales críticas, como:  
- **Conteo de frentes (Facing Count):** número de unidades visibles de cada SKU en la góndola. Es indicador de exposición de la marca. Por ejemplo, un modelo de CV puede contar los frentes automáticamente para comparar contra el planograma.  
- **Participación de estantería (Share-of-Shelf):** proporción de frentes o área dedicada a cada marca o categoría, análogo al market share basado en espacio. Se calcula como (frentes de marca ÷ total de frentes de la categoría). CV permite cuantificar esta “cuota” con precisión.  
- **Roturas de stock (OOS – *Out-of-Stock*):** detección de espacios vacíos donde debería haber un producto. El sistema identifica lugares donde falta un frontal esperado, comparando la imagen real con el planograma. Según Ou *et al.*, el pipeline detecta estantes y productos, y usa algoritmos de alineamiento para señalar faltantes.  
- **Cumplimiento de planograma:** grado en que la disposición real coincide con la planograma de la tienda. Implica verificar que cada producto esté en la posición correcta. A nivel computacional, se extraen listas de SKUs esperados vs detectados por fila y se calcula la correspondencia óptima (por ejemplo, usando Needleman–Wunsch). Se reporta un score (o error) de cumplimiento.  
- **Monitoreo histórico por tienda:** mantener una base de datos de métricas por tienda/fecha (facings, OOS, share-of-shelf, cumplimiento). Esto exige almacenar los resultados de cada foto (meta: fecha, tienda, tipo de exhibición) para análisis longitudinal (por ejemplo, analizar tendencia de venta o roturas recurrentes).  

Estos KPIs son críticos en retail moderno. Estudios previos señalan que la visión artificial en góndolas mejora la precisión y rapidez de auditorías (p. ej., Walgreens implementó robots escáneres de góndolas). En resumen, buscamos una solución que, a partir de fotografías de estanterías de productos adhesivos, entregue automáticamente: conteo de frentes, detección de faltantes, validación de planogramas y registro histórico por tienda, con calidad comparable a auditorías manuales.  

## Estrategia de conjunto de datos  
Dado el corto plazo y pocos datos iniciales (fotos limitadas antes de agosto), la estrategia combina recolección cuidadosa con augmentación agresiva y fuentes externas:  
- **Protocolo de captura:** Definir un proceso estandarizado para fotos de góndolas (p. ej., frontal ortogonal, buena iluminación, distancia fija, incluir etiquetas de góndola). Cada imagen debe registrar metadatos: tienda, fecha/hora, tipo de exhibición (estante normal, endcap, piso), dispositivo/cámara y condiciones de luz. Idealmente varias fotos de la misma góndola (panoramizadas) para crear “shelves virtuales” como en Ou *et al.*.  
- **Cantidad mínima:** Inicialmente, planificar al menos 50–100 imágenes de diferentes tiendas y distribuciones. Aunque parezca poco, aprovecharemos técnicas de few-shot: un detector general (por ejemplo, pre-entrenado en COCO) se puede afinar con este conjunto pequeño. Cada imagen debería contener varias cajas/adhesivos de distintas marcas.  
- **Etiquetado:** Usar bounding boxes por frontal visible. Alternativamente, instancia-segmentation solo si hay mucho solapamiento; de otro modo, CC-Rect es suficiente. Cada etiqueta incluirá una jerarquía (p. ej. `Henkel > Loctite 401® > Transparente 3g`). Incluir atributos extra: tamaño de presentación (mini, normal), color clave de packaging. Marcar también si el producto está volteado o parcialmente oculto. Seguir recomendaciones de anotación retail: resoluciones altas (mín 1024p), orientación consistente y etiquetas SKU-level.  
- **Fuentes externas:** Para compensar pocos datos reales, integrar imágenes de catálogo/web: fotos de envases (“packshots”) de los SKU objetivo. Estas imágenes ayudan a entrenar la parte de clasificación fina. También se pueden generar imágenes sintéticas: *domain randomization* colocando los modelos 3D de los envases en fondos variados (fondo blanco, fondo de góndola aleatorio) simulando diferentes ángulos e iluminación. Adicionalmente, se recomienda aplicar aumentos de datos clásicos sobre las fotos reales: rotaciones pequeñas, cambios de brillo/color, recortes, flip horizontal, e incluso *MixUp*/CutMix con imágenes de diferentes góndolas para ampliar la variabilidad.  
- **Datos sintéticos y complementarios:** Generar ejemplos sintéticos de góndolas (p. ej., usar piezas de banco de imágenes sobre fondos de tienda). Domain Randomization (aleatorizar posición, iluminación, escala de los productos en imágenes 3D) puede robustecer el modelo a condiciones reales. Crear un pequeño conjunto de imágenes con solamente un producto (packshots sobre fondo neutro) y etiquetarlos también, para entrenar el clasificador de SKU de manera *fine-tuning* con pocos ejemplos por clase.  
- **Jerarquía de clases:** Definir la taxonomía desde marca hasta SKU variante. Por ejemplo: nivel 1 = Marca (Henkel, Sika, Afix…), nivel 2 = Línea de producto (Loctite, Sista…), nivel 3 = SKU (por referencia exacta), nivel 4 = variante (color, tamaño de envase). Cada imagen almacenará además metadatos (storeID, fecha, tipo de exhibición, ID cámara) en formato JSON o base de datos vinculada para uso histórico.  

_Ejemplo ilustrativo de una imagen de estantería (góndola de supermercado con productos alineados), donde cada botella visible corresponde a un frente de producto a detectar._ El modelo procesará fotos como esta para extraer *bounding boxes* de cada frente. Mediante anotación a nivel de SKU (y jerarquía marca–producto), se podrá medir facings y cuota de estantería por marca.  

## Etiquetado y herramientas de anotación  
Para maximizar calidad y eficiencia en anotación:  
- **Esquema de anotación:** Se emplearán bounding boxes para los frentes. Opcionalmente, segmentación de instancia si hay gran solapamiento (caso de adsorción frontal duplicada). Cada etiqueta debe incluir el SKU y atributos (presentación, color). Se anotarán también las áreas vacías de estante (espacios en blanco) para ayudar a detección de OOS.  
- **Etiquetas adicionales:** *Planogramas digitales:* es útil anotar filas o niveles de estante (p. ej., asignar cada caja a su estante físico) para correlacionar posiciones. Etiquetar lugares de stock (paletas, rebaje de piso) si los hay. Incluir etiquetas de *endcaps* o exhibiciones secundarias como metadatos.  
- **Herramientas:** Se recomiendan plataformas de anotación con soporte de objetos densos. Ejemplos: [CVAT](https://github.com/opencv/cvat) (gratuito), [LabelImg](https://github.com/tzutalin/labelImg) (sencillo), supervisores como Labelbox o Supervisely (de pago). CVAT permite cargar etiquetas JSON, soporte VOC/COCO. Roboflow o Supervisely pueden facilitar gestión de versiones y colaboración.  
- **Procedimiento:** Usar un flujo *modelo-en-el-bucle* (self-labeling): entrenar iterativamente un detector preliminar con los datos anotados hasta el momento, aplicar al resto de imágenes, y corregir automáticamente las detecciones (semi-automático). Ou *et al.* redujeron tiempo manual aplicando clustering y etiquetado automático previo.  
- **Presupuesto de anotación:** Suponiendo ~20 productos por foto, un anotador experimentado puede tardar 3–5 minutos en dibujar y etiquetar cada imagen (calidad alta). Por tanto, etiquetar 100 imágenes llevaría 5–8 horas de trabajo humano. El costo asociado dependerá de la tarifa por hora del servicio de anotación o del personal interno. Incluiríamos además tiempo para revisión de calidad (~20%). Planificar un equipo pequeño de etiquetadores (2–3 personas) trabajando 1–2 semanas para generar el dataset inicial, según volumen objetivo.  

## Técnicas para pocos datos y aprendizaje incremental  
Dada la escasez de datos iniciales, se priorizan métodos de **few-shot y transferencia**:  
- **Transfer Learning:** Partir de detectores generales pre-entrenados (COCO, ImageNet). Por ejemplo, cargar pesos de YOLOv8/RetinaNet y ajustar con nuestras imágenes específicas de adhesivos. Esto acelera convergencia y mejora precisión en pocas muestras. Evidencia reciente indica que este enfoque es muy efectivo: Ou *et al.* (2025) muestran que, aun con pocos ejemplos nuevos, modelos tipo Transformer mantuvieron alta precisión (>98%) tras fine-tuning.  
- **Aprendizaje métrico:** Para reconocimiento específico de SKU (identificación de producto), usar redes *siamés* o basadas en tripletes. La obra de Pietrini *et al.* (2024) usa una MobileNetV3 con pérdida triplete para aprender un espacio de características donde cada SKU es cercano a su prototipo. Con FAISS (biblioteca de búsquedas rápidas), lograron 93% de *Top-1 accuracy* en identificación de productos nunca antes vistos en el entrenamiento. Prototypical networks de Snell et al. o arquitecturas tipo Siamese permiten clasificar nuevos SKUs con pocos ejemplos (k-shot) midiendo distancias en el espacio de embedding.  
- **Contrastive / Self-Supervised:** Pre-entrenar el extractor de características en gran cantidad de imágenes (incluso no etiquetadas) usando SimCLR o DINO (transformers auto-supervisados) puede mejorar la representación visual antes de entrenar el detector. Este pre-entrenamiento “sin etiquetas” es útil cuando hay muchas imágenes de estantes sin anotar.  
- **Active Learning:** Durante la fase inicial, utilizar selección activa: el modelo identifica imágenes o regiones de alta incertidumbre para ser anotadas manualmente primero. Esto puede reducir el número de imágenes necesarias para lograr una buena cobertura de variantes de producto.  
- **Aprendizaje incremental:** Implementar la capacidad de agregar nuevos SKUs paulatinamente. Por ejemplo, entrenar un clasificador incremental (lista de verificación por línea) que acepte nuevos productos sin reentrenar desde cero. Esto es esencial ya que el listado exacto de SKUs no está predefinido.  

## Arquitecturas de detección y reconocimiento (comparativa)  
Existen múltiples enfoques de detección/segmentación de objetos. A continuación, se resumen los más relevantes, con ventajas y desventajas:

| Modelo                    | Tipo        | Precisión (*)           | Velocidad      | Coste anotación | Comentarios clave                                                                                   |
|---------------------------|-------------|-------------------------|----------------|-----------------|----------------------------------------------------------------------------------------------------|
| **Faster R-CNN**          | 2 etapas    | Alta, referencia en COCO | Lento (CPU)<br>Medio (GPU)  | Medio (bbs)    | Robusto en alta densidad; requiere anclas y dos fases. Predice bounding boxes bien ajustados.      |
| **Mask R-CNN**            | 2 etapas    | Muy alta                | Muy Lento      | Alto (más mascaras) | Igual que Faster RCNN + segmentación; útil si interesa área precisa de cada objeto.                |
| **RetinaNet**             | 1 etapa<br> Focal Loss | Alta-media (mAP≈0.75 en tests reales) | Rápido (GPU)   | Medio           | Un solo paso con focal loss. Buen compromiso precisión-velocidad. Usado por Pietrini (mAP~0.752). |
| **YOLOv7 / YOLOv8**       | 1 etapa, anclas | Muy alta-1 (YOLOv8: mAP@50≈99.4% estantes) | Muy rápido     | Bajo            | Diseño muy eficiente para tiempo real. YOLOv8 de Ultralytics mostró recall/precisión superiores a DETR en este dominio. Implementación muy difundida (Python, C++).       |
| **DETR / Deformable DETR**| 1 etapa, transformer | Alta (≫pero detecta todo sin anclas) | Lento (requiere GPU potente, converge lento) | Bajo (bbs)    | End-to-end sin anclas; muy flexible en escenas complicadas, pero más lento en inferencia. Ou *et al.* encontraron que DETR deformable daba menor mAP que YOLOv8 en góndolas. |
| **Otros (CenterNet, SSD)**| 1 etapa     | Media                    | Rápido         | Bajo            | Ejemplos: CenterNet (p. ej. **CornerNet**, CNT), SSD (menor performance en entornos densos). Pueden explorar si hay bibliotecas disponibles. |

(*) mAP o accuracy de referencia en escenarios retail reales.  
Como referencia, Ou *et al.* compararon YOLOv8 vs Deformable DETR: YOLOv8 alcanzó 99.41% mAP@50 en detección de estantes y 95.7% en productos, superando a DETR deformable. Pietrini *et al.* (2024) usaron RetinaNet con ~0.752 mAP en su dataset de prueba. En la práctica, redes tipo YOLO/RetinaNet brindan rapidez deseable para demo (inferencia <100ms/imagen) y mAP alto, mientras que transformers aportan robustez al alineamiento y detección de filas con menor paralelismo.

## Re-identificación y seguimiento de producto  
Además de detección puntual, es útil **re-identificar** productos entre imágenes o en video (p.ej., asegurar que un mismo SKU visto en dos fechas distintas reciba la misma etiqueta). Esto se aborda con:  
- **Descriptores visuales embebidos:** usar el extractor entrenado por triplet/Siamese para indexar una base de datos de imágenes “galería” (packshots o fotos de referencia) con FAISS, de modo que cada detección nueva se corresponda con el SKU más cercano en espacio de características. De este modo se logra rastrear un producto aunque cambie ligeramente su orientación.  
- **Segmentación longitudinal:** en escenas de video/cámara fija, técnicas de *tracking* multi-objeto (p.ej., SORT, DeepSORT) pueden mantener ID temporal de cajas detectadas. Sin embargo, para estanterías esto es menos crítico que en video en vivo.  
- **Almacenamiento histórico:** cada detección puede vincularse con su SKU e insertar un registro en la base de datos. El esquema mínimo sugerido podría incluir tablas:  
  - **Productos (SKU)**: SKU_ID, nombre, marca, atributos.  
  - **Tiendas/Ubicaciones**: tienda_ID, nombre, parámetros físicos.  
  - **Observaciones**: (tienda_ID, fecha, SKU_ID, count_frentes, dato_adicional).  
Esto permitirá consultas como “total de frentes de X en tienda Y en la última semana” o historiales de cambios.  

## Herramientas y flujo de trabajo de anotación  
- **Software de etiquetado:** Recomendamos CVAT (open-source), Roboflow o Supervisely. Permiten colaboración, manejo de grandes datasets y exportación a formatos YOLO/COCO. CVAT es ampliamente usado en proyectos industriales.  
- **Asistente de modelo-en-el-bucle:** Entrenar iterativamente un detector inicial con datos anotados y aplicar sobre nuevos lotes de imágenes sin anotar. Corregir o confirmar detecciones del modelo (etiqueta rápida) ahorra esfuerzo. Ou *et al.* usaron clustering automático para asignar productos similares y reducir anotación manual.  
- **Calidad de la anotación:** Incluir revisiones cruzadas (dos anotadores por imagen) para SKU críticos. Mantener un pequeño conjunto de validación anotado con alta precisión para evaluar el modelo y evitar el sobre-ajuste en datos malos.  
- **Presupuesto de anotación:** Considerando ~$0.02–0.05 USD por bounding box (en servicios profesionales) o el salario local de analistas de datos, y ~20 boxes por foto, etiquetar 100 fotos podría costar ~$40–$100 USD o unas 5–8 horas de trabajo humano (salario estimado). Estos valores son muy aproximados. El mayor costo real viene de verificar y limpiar anotaciones, por lo que la estrategia de autolabeling/active learning es clave.

## Roadmap de implementación (demo en agosto)  
Presentamos un cronograma de alto nivel con tareas críticas (julio-agosto 2026):

```mermaid
gantt
    title Roadmap de implementación (julio–agosto 2026)
    dateFormat  YYYY-MM-DD
    section Preparación
    Definir requerimientos y etiqueta   :crit, des1, 2026-07-25, 5d
    Seleccionar hardware/software       : des2, 2026-07-30, 2d
    section Recolección y Anotación
    Captura inicial de imágenes        :act1, 2026-08-01, 7d
    Etiquetado rápido (bounding boxes) :act2, 2026-08-04, 10d
    section Entrenamiento y Ajuste
    Fine-tuning modelo base            :act3, 2026-08-10, 7d
    Incorporar datos sintéticos/augment: act4, 2026-08-15, 5d
    Reentrenamiento final              :crit, act5, 2026-08-20, 5d
    section Evaluación y Despliegue
    Validación en entorno de prueba    :des3, 2026-08-25, 3d
    Optimización e integración         :des4, 2026-08-28, 4d
    Demo y ajustes finales             :crit, des5, 2026-09-01, 3d
```

Durante julio se definirán clases, etiquetas y se preparará el pipeline de anotación. De inicios de agosto a mediados, se recolectarán y anotarán imágenes con el protocolo establecido. Paralelamente, se configurará un repositorio de código (p. ej. en PyTorch) e infra para entrenamiento (GPU). En la segunda quincena de agosto se realizarán ciclos de entrenamiento/validación usando transfer learning y pocos ejemplos, ajustando hiperparámetros (tasa de aprendizaje, tamaño de batch) según los resultados. Para la demo final, el modelo más liviano y preciso (ej. YOLOv8 pequeño o RetinaNet) se implementará en un prototipo, buscando inferencia <100ms por imagen. Se decidirá despliegue *edge* (p. ej. Jetson) o en la nube según latencia requerida (ideal <200ms).  

## Evaluación y métricas  
Para medir el desempeño del sistema, se propone lo siguiente:  
- **Detección de objetos:** *mAP@0.5* (media de precisión promedio) y *precisión/recall* de bounding boxes por SKU. Se puede usar COCO mAP@50 y mAP@[.5:.95] para análisis fino. En estudios (Ou *et al.*, 2025) se logró mAP@50 del 99.4% en detección de estantes y 95.7% en productos con YOLOv8, lo cual indica un estándar de excelencia.  
- **Clasificación (SKU):** Exactitud Top-1 y Top-5 en un conjunto de prueba. Pietrini *et al.* reportaron 93% Top-1 usando embeddings y búsqueda con FAISS. Para muestras no vistas, se apuntaría a >90% Top-1 con pocos ejemplos.  
- **Facings y Share-of-shelf:** Comparar conteo automático vs manual en muestras de referencia. Métrica de error porcentual en facings por SKU. También evaluar error en “share-of-shelf” calculado automáticamente vs auditoría humana en algunos estantes.  
- **Cumplimiento de planograma:** Calcular F1 o accuracy de los items correctamente detectados como presentes/ausentes en la ubicación correcta. Alternativamente usar la longitud de alineamiento (Needleman–Wunsch) entre planograma y realograma como indica Ou *et al.*. Idealmente, >95% de cumplimiento en casos de cumplimiento real, y alta sensibilidad para detectar desviaciones.  
- **Velocidad e infraestructura:** Medir tiempo promedio de inferencia por imagen (target <0.1–0.2s) y uso de recursos. Esto es crucial para decidir edge vs nube.  

Se establecerá un protocolo de evaluación con un conjunto de prueba independiente: fotos adicionales de góndolas no usadas en entrenamiento, de diversas tiendas y condiciones. Allí se medirán todas las métricas anteriores.  

_Figura de ejemplo de estantería (bebidas), que ilustra variaciones de fondo e iluminación. Sistemas robustos deben manejar esta diversidad. En la imagen se aprecia la necesidad de distinguir cada botella (SKU distinto) incluso con reflejos._ Estos ejemplos reales muestran retos como brillos, oclusiones parciales y alta densidad de objetos. Es importante que el dataset de entrenamiento capture esta variabilidad para lograr buena generalización.  

## Datasets y recursos recomendados  
Para acelerar el desarrollo, se pueden aprovechar conjuntos de datos públicos y código abierto:  
- **SKU-110K (Goldman et al. 2019):** ∼11,700 imágenes de góndola con objetos densos (crowded scenes). Útil para pre-entrenar el detector (single-clase “objeto”). Cada imagen tiene decenas de frentes, sumando >110,000 SKUs únicos. Está en formato YOLO y es un benchmark estándar para retail.  
- **SHARD & SHAPE (Pietrini et al. 2024):** Dos datasets novel presentados en [9]: SHARD (anotación de filas de estante) y SHAPE (productos con etiquetas SKU-level). Aunque no son públicos gratuitos, la publicación provee ejemplos y código. Citar su enfoque puede orientar nuestro pipeline (ellos logran 93% Top-1 con triplet).  
- **Grocery Shelves (Unidata, 2021):** ∼5,000 imágenes reales con anotaciones de frentes, incluso condiciones de oclusión. Ideal para complementar datos si se consigue acceso.  
- **GroZi/Grocery Products (Varol et al. 2015):** Conjuntos clásicos pequeños (≈10,000 imágenes) con etiquetas de producto en escenarios reales y de estudio. Aunque limitados, dan ejemplos de anotación y pueden ayudar como baseline.  
- **Roboflow Universe:** Conjuntos comunitarios anotados (p. ej. “supermarket-shelf”, “CapriSun bottles”, etc.). Útiles para probar modelos pre-entrenados o para generar más ejemplos sintéticos.  

#### Tabla 1. Resumen de datasets  
| Dataset            | Imágenes    | Clases   | Anotaciones          | Fuente/Notas                        |
|--------------------|------------:|---------:|----------------------|-------------------------------------|
| SKU-110K           | 11,743      | 1 (objeto) | Bounding boxes (dense) | CVPR 2019 (Goldman)   |
| SHAPE (Retail)     | ~5,000*     | ~471 SKUs  | Bounding boxes (SKU)   | Pietrini et al. 2024      |
| GroZi-120          | ~11,000     | 120 products | Bounding boxes     | Varol et al. 2015 (CC-BY licence)   |
| GroceryShelves (UniData) | 5,000+ | Varios SKU  | Bounding boxes, facings | Com. privada      |
| RPC (Retail PC)    | ~83,000     | 200      | Rec. cajas individuales | Checkout dataset (no estante)     |  

(\* Cantidad aproximada en SHAPE/SHARD combinados). Estos recursos pueden servir para *pre-entrenar* modelos o comparar rendimiento. También consultar repositorios: por ejemplo, el código de **Shelf Management** en GitHub y [Ou et al. 2025] dispone open-source parcial de su pipeline.

## Implementación práctica y código sugerido  
- **Frameworks:** Se recomienda **PyTorch** con librerías de detección maduras: [Detectron2](https://github.com/facebookresearch/detectron2), [MMDetection](https://github.com/open-mmlab/mmdetection) o [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) (que incluye YOLOv8 pre-entrenados y es fácil de usar). Para ensamblar planogramas virtuales, librerías de visión computacional estándar (OpenCV) y algoritmos como Needleman–Wunsch se pueden implementar siguiendo Ou *et al.*.  
- **Pesos pre-entrenados:** Usar modelos off-the-shelf: YOLOv8 (peso “large” o “nano” según recurso), Faster R-CNN (COCO), Mask R-CNN, DETR (Facebook/huggingface). Para reconocimiento de productos, cargar MobileNetV3 pre-entrenado y afinar con pérdida triplete. FAISS (Facebook) es excelente para búsqueda en embeddings.  
- **Entrenamiento inicial:** Dividir las imágenes etiquetadas en train/val (80/20). Usar early stopping y validación periódica de mAP. Monitorizar tanto métricas globales (mAP) como por clase (algunas SKUs raras). Ajustar pesos de las clases si hay desbalance. Para facilitar, herramientas como **Weights & Biases** o TensorBoard ayudan a visualizar curvas de entrenamiento.  
- **Código abierto:** Revisar repositorios relevantes: e.g. [Shelf Management GitHub](https://github.com/rokopi-byte/shelf_management), [Ultralytics YOLOv8 examples](https://docs.ultralytics.com/), [Detectron2 retail tutorials](https://detectron2.readthedocs.io/). También existen implementaciones de prototipos de few-shot (PyTorch Metric Learning libraries) y de frameworks DINO/SIMCLR (GitHub oficial de Facebook/Google).  
- **Pruebas de campo:** Desde el inicio, probar el detector en imágenes reales no vistas (por ejemplo, varias fotos tomadas en espejo con smartphone). Ajustar hiperparámetros si el modelo generaliza mal a condiciones reales (algunas iteraciones de fine-tuning en imágenes nuevas).  
- **Despliegue:** Para la demo, empaquetar el modelo en un pequeño servidor web o dispositivo embedded. Ultralytics permite exportar a ONNX/Edge (para Jetson). Apuntar a inferencia <150ms para UX ágil.

## Evaluación continua y métricas finales  
Además de las métricas de detección/clasificación, se sugiere:  
- **Evaluación funcional:** Validar informes generados (p. ej. reporte de cumplimiento de planograma) revisándolos contra auditoría manual en unas pocas tiendas piloto.  
- **Feedback loop:** Registrar errores frecuentes (falsos positivos, confusiones de SKU) y re-entrenar con ejemplos correctivos en un segundo ciclo.  
- **Protocolo de pruebas:** Mantener un conjunto fijo de imágenes de prueba (diversas tiendas/ángulos) inalterado. Cada cambio de modelo se evalúa ahí y en tráfico real simulado (fotos diarias).  

## Recursos recomendados  
**Papers clave:** revisar Pietrini *et al.* 2024 (nuevos datasets SHAPE/SHARD); Ou *et al.* 2025 (pipeline a gran escala con YOLOv8). La revisión de Wei *et al.* 2020 cubre retos generales y datasets públicos. Además, consultar la documentación de YOLOv8 (Ultralytics) para ejemplos de entrenamiento en retail.  
**Bases de datos abiertas:** SKU-110K, GroZi-120, RPC (retail checkout), COCO (para pre-entrenamiento genérico), además de explorar *Roboflow Universe* para datasets pequeños relevantes.  
**Herramientas y código:** Ultralytics YOLOv8 (GitHub), Detectron2, MMDetection, y bibliotecas de *metric learning* en PyTorch (por ejemplo, [pytorch-metric-learning](https://github.com/KevinMusgrave/pytorch-metric-learning)). Para anotación: [CVAT](https://github.com/opencv/cvat), [Supervisely](https://supervise.ly/), [Labelbox](https://labelbox.com/).  
**Marcos de pre-entrenamiento:** usar imagenet/COCO para la parte visual; SimCLR/DINO (repositorios oficiales) si se considera pretraining especial sobre datos no anotados de góndolas.  

En conjunto, esta estrategia integral (datos, modelos, evaluación, despliegue) maximiza las probabilidades de entregar una demo funcional en agosto con prestaciones útiles (detección precisa y métricas de estante automatizadas).  

**Fuentes:** Se citan trabajos recientes y recursos técnicos clave utilizados como referencia.