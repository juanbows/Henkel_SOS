# Diseno de recoleccion de datos y Supabase

## 1. Objetivo

El sistema debe capturar fotos de gondolas y guardar contexto suficiente para que cada resultado del modelo sea trazable por tienda, tipo de exhibicion, fecha, categoria, foto y version de modelo.

La idea no es solo entrenar un detector. La idea es construir una base historica de ejecuciones para responder preguntas como:

- Cuantos facings tuvo Henkel por tienda y fecha.
- Que share-of-shelf tuvo una marca en una exhibicion especifica.
- Donde hubo agotados o espacios vacios.
- Que fotos fueron usadas para entrenamiento y cuales solo para inferencia.
- Que version de modelo genero cada prediccion.

Supabase debe ser la fuente estructurada de verdad para metadata, resultados e historico. Las imagenes y artefactos pesados pueden vivir en Supabase Storage o en almacenamiento externo, pero siempre referenciados desde tablas.

## 2. Concepto central

La unidad principal no deberia ser "foto" aislada. La unidad correcta es una **sesion de captura**.

Una sesion representa una visita o levantamiento en una tienda, en una fecha, sobre un tipo de exhibicion y una zona/categoria.

Ejemplo:

```text
store: Homecenter Calle 80
capture_session: 2026-07-29 tarde
exhibition_type: gondola_regular
category: adhesivos_selladores
photos: 8 imagenes
model_run: detector_v0.1 + recognizer_v0.1
outputs: detecciones, conteos, share-of-shelf
```

Esto permite que varias fotos pertenezcan al mismo contexto comercial y despues se consoliden metricas por tienda/exhibicion.

## 3. Flujo de datos recomendado

```text
Captura en campo
  -> Registro de tienda/exhibicion/sesion
  -> Carga de fotos originales
  -> Normalizacion local
  -> Anotacion o inferencia
  -> Detecciones por foto
  -> Reconocimiento de SKU
  -> Conteos y share-of-shelf
  -> Sincronizacion con Supabase
```

El modelo no "aprende" directamente la tienda como clase visual. La tienda y tipo de exhibicion deben entrar como metadata asociada a la foto/sesion. Esa metadata sirve para filtrar, evaluar, auditar y eventualmente entrenar modelos o reglas especificas por formato de exhibicion.

## 4. Tipos de exhibicion

Conviene normalizar los tipos de exhibicion desde el inicio. Propuesta inicial:

```text
gondola_regular        Gondola lineal normal
endcap                 Punta de gondola
island                 Isla o exhibicion central
checkout               Zona de caja
counter_display        Exhibidor de mostrador
floor_display          Exhibicion de piso
promo_block            Bloque promocional temporal
warehouse_shelf        Estanteria tipo bodega
other                  Otro
```

Tambien se puede guardar una descripcion libre, pero el campo normalizado debe existir para reportes.

## 5. Estructura local de datos

La estructura local debe reflejar lo que se subira a Supabase.

```text
data/
  raw/
    photos/
      <store_code>/
        <session_code>/
          original/
            IMG_001.jpg
            IMG_002.jpg
    packshots/
      <brand>/
        <sku_id>/
          front.jpg
          angled.jpg
    metadata/
      stores.csv
      exhibition_types.csv
      capture_sessions.csv
      photos.csv
      skus.csv
      annotation_policy.md
  interim/
    normalized_photos/
      <session_code>/
        photo_000001.jpg
    cvat_exports/
      <session_code>/
    predictions/
      <run_id>/
    crops/
      <run_id>/
  processed/
    detection_yolo/
    recognition/
    gallery/
  splits/
```

Ejemplo de nombres:

```text
store_code: HC_CALLE80
session_code: HC_CALLE80_20260729_PM_GONDOLA_REGULAR_ADHESIVOS
photo_id: HC_CALLE80_20260729_PM_GONDOLA_REGULAR_ADHESIVOS_0001
```

La ruta humana ayuda, pero la llave real debe ser un UUID o un ID estable en Supabase.

## 6. Metadata local minima

### `stores.csv`

```text
store_id,store_code,store_name,retailer,city,address,latitude,longitude,status
```

Ejemplo:

```text
uuid,HC_CALLE80,Homecenter Calle 80,Homecenter,Bogota,,,,active
```

### `exhibition_types.csv`

```text
exhibition_type_code,name,description
```

Ejemplo:

```text
gondola_regular,Gondola regular,Gondola lineal principal
endcap,Punta de gondola,Exhibicion al final del pasillo
```

### `capture_sessions.csv`

```text
session_id,session_code,store_id,exhibition_type_code,category,capture_date,captured_by,device,notes
```

Ejemplo:

```text
uuid,HC_CALLE80_20260729_PM_GONDOLA_REGULAR_ADHESIVOS,uuid,gondola_regular,adhesivos_selladores,2026-07-29,operador_1,iphone_15,
```

### `photos.csv`

```text
photo_id,session_id,file_name,local_path,storage_bucket,storage_path,width,height,sha256,captured_at,photo_order,quality_status,notes
```

`quality_status` puede ser:

```text
pending
accepted
rejected_blurry
rejected_duplicate
rejected_bad_angle
rejected_partial
```

### `skus.csv`

```text
sku_id,brand,line,product_name,presentation,barcode,status,notes
```

### `photo_usage.csv`

Sirve para separar fotos de entrenamiento, validacion, test e inferencia historica.

```text
photo_id,usage_type,split_name,assigned_at,notes
```

`usage_type`:

```text
training
validation
test
inference_only
rejected
```

## 7. Modelo de datos Supabase

### 7.1 Tablas maestras

#### `stores`

Guarda tiendas.

```sql
create table stores (
  id uuid primary key default gen_random_uuid(),
  store_code text unique not null,
  store_name text not null,
  retailer text,
  city text,
  address text,
  latitude double precision,
  longitude double precision,
  status text not null default 'active',
  created_at timestamptz not null default now()
);
```

#### `exhibition_types`

Catalogo de tipos de exhibicion.

```sql
create table exhibition_types (
  code text primary key,
  name text not null,
  description text
);
```

#### `skus`

Catalogo de productos.

```sql
create table skus (
  id uuid primary key default gen_random_uuid(),
  sku_code text unique not null,
  brand text not null,
  line text,
  product_name text not null,
  presentation text,
  barcode text,
  status text not null default 'active',
  created_at timestamptz not null default now()
);
```

### 7.2 Captura y archivos

#### `capture_sessions`

Una visita o levantamiento en tienda.

```sql
create table capture_sessions (
  id uuid primary key default gen_random_uuid(),
  session_code text unique not null,
  store_id uuid not null references stores(id),
  exhibition_type_code text not null references exhibition_types(code),
  category text not null,
  captured_by text,
  device text,
  capture_started_at timestamptz,
  capture_finished_at timestamptz,
  notes text,
  created_at timestamptz not null default now()
);
```

#### `photos`

Cada imagen original o normalizada.

```sql
create table photos (
  id uuid primary key default gen_random_uuid(),
  photo_code text unique not null,
  session_id uuid not null references capture_sessions(id),
  storage_bucket text,
  storage_path text,
  original_file_name text,
  width integer,
  height integer,
  sha256 text unique,
  captured_at timestamptz,
  photo_order integer,
  quality_status text not null default 'pending',
  notes text,
  created_at timestamptz not null default now()
);
```

#### `photo_usage`

Controla si una foto se usa para entrenamiento, validacion, test o solo historico.

```sql
create table photo_usage (
  id uuid primary key default gen_random_uuid(),
  photo_id uuid not null references photos(id),
  usage_type text not null,
  split_name text,
  assigned_at timestamptz not null default now(),
  notes text,
  unique(photo_id, usage_type, split_name)
);
```

### 7.3 Anotaciones humanas

#### `annotation_jobs`

Agrupa una tarea de anotacion.

```sql
create table annotation_jobs (
  id uuid primary key default gen_random_uuid(),
  name text not null,
  source text,
  status text not null default 'pending',
  created_at timestamptz not null default now()
);
```

#### `annotations`

Cajas humanas por foto.

```sql
create table annotations (
  id uuid primary key default gen_random_uuid(),
  photo_id uuid not null references photos(id),
  annotation_job_id uuid references annotation_jobs(id),
  class_name text not null,
  sku_id uuid references skus(id),
  x1 double precision not null,
  y1 double precision not null,
  x2 double precision not null,
  y2 double precision not null,
  occluded boolean not null default false,
  truncated boolean not null default false,
  quality_status text not null default 'accepted',
  created_at timestamptz not null default now()
);
```

### 7.4 Modelos e inferencias

#### `model_versions`

Versiona detector, reconocedor o pipeline.

```sql
create table model_versions (
  id uuid primary key default gen_random_uuid(),
  model_name text not null,
  model_type text not null,
  version text not null,
  git_commit text,
  artifact_uri text,
  metrics jsonb,
  created_at timestamptz not null default now(),
  unique(model_name, version)
);
```

#### `inference_runs`

Cada ejecucion del pipeline.

```sql
create table inference_runs (
  id uuid primary key default gen_random_uuid(),
  run_code text unique not null,
  session_id uuid references capture_sessions(id),
  detector_model_id uuid references model_versions(id),
  recognizer_model_id uuid references model_versions(id),
  status text not null default 'running',
  started_at timestamptz not null default now(),
  finished_at timestamptz,
  params jsonb,
  notes text
);
```

#### `detections`

Cajas predichas por el detector.

```sql
create table detections (
  id uuid primary key default gen_random_uuid(),
  inference_run_id uuid not null references inference_runs(id),
  photo_id uuid not null references photos(id),
  class_name text not null,
  confidence double precision not null,
  x1 double precision not null,
  y1 double precision not null,
  x2 double precision not null,
  y2 double precision not null,
  row_id integer,
  created_at timestamptz not null default now()
);
```

#### `sku_predictions`

Reconocimiento de SKU para cada deteccion.

```sql
create table sku_predictions (
  id uuid primary key default gen_random_uuid(),
  detection_id uuid not null references detections(id),
  sku_top1 uuid references skus(id),
  score_top1 double precision,
  sku_top2 uuid references skus(id),
  score_top2 double precision,
  sku_top3 uuid references skus(id),
  score_top3 double precision,
  status text not null default 'predicted',
  created_at timestamptz not null default now()
);
```

`status`:

```text
predicted
low_confidence
unknown
human_confirmed
human_corrected
```

### 7.5 Metricas comerciales

#### `facing_counts`

Conteos agregados por corrida/foto/fila/SKU.

```sql
create table facing_counts (
  id uuid primary key default gen_random_uuid(),
  inference_run_id uuid not null references inference_runs(id),
  photo_id uuid references photos(id),
  store_id uuid not null references stores(id),
  exhibition_type_code text not null references exhibition_types(code),
  row_id integer,
  sku_id uuid references skus(id),
  brand text,
  count integer not null,
  uncertain_count integer not null default 0,
  created_at timestamptz not null default now()
);
```

#### `share_of_shelf`

Participacion por marca o SKU.

```sql
create table share_of_shelf (
  id uuid primary key default gen_random_uuid(),
  inference_run_id uuid not null references inference_runs(id),
  store_id uuid not null references stores(id),
  exhibition_type_code text not null references exhibition_types(code),
  photo_id uuid references photos(id),
  aggregation_level text not null,
  entity_code text not null,
  total_facings integer not null,
  share_by_count double precision not null,
  total_area double precision,
  share_by_area double precision,
  created_at timestamptz not null default now()
);
```

`aggregation_level`:

```text
brand
sku
line
```

## 8. Relacion entre Supabase y archivos

Recomendacion:

- Supabase Postgres: metadata, llaves, anotaciones, predicciones y metricas.
- Supabase Storage: fotos originales, fotos normalizadas, visualizaciones, crops seleccionados y reportes livianos.
- GitHub: codigo, configs, documentacion y migraciones SQL.
- No guardar imagenes pesadas en Git.

Buckets sugeridos:

```text
raw-photos
normalized-photos
packshots
inference-visualizations
training-artifacts
```

Ruta sugerida en Storage:

```text
raw-photos/<store_code>/<session_code>/<photo_code>.jpg
normalized-photos/<store_code>/<session_code>/<photo_code>.jpg
packshots/<brand>/<sku_code>/<file_name>.jpg
```

## 9. Que informacion se le debe pedir al usuario/operador al cargar fotos

Campos obligatorios:

- Tienda.
- Tipo de exhibicion.
- Categoria.
- Fecha/hora de captura.
- Fotos.

Campos recomendados:

- Usuario que captura.
- Dispositivo.
- Observaciones.
- Si la exhibicion es promocional.
- Si hay planograma esperado.
- Si la foto es completa o por tramo.

Interfaz minima:

```text
Seleccionar tienda
Seleccionar tipo de exhibicion
Seleccionar categoria
Cargar una o varias fotos
Confirmar calidad visual
Enviar
```

## 10. Como se vincula esto al modelo

El pipeline de inferencia debe recibir un `session_id` o `photo_id`, no solo una ruta de imagen.

Flujo ideal:

```text
1. Usuario crea capture_session en Supabase.
2. Usuario sube fotos y se crean registros en photos.
3. Script descarga o lee las fotos asociadas a session_id.
4. Modelo genera detecciones.
5. Script inserta inference_run.
6. Script inserta detections.
7. Script inserta sku_predictions.
8. Script calcula e inserta facing_counts y share_of_shelf.
```

Comando futuro:

```bash
python -m facings.pipeline \
  --session-id <uuid> \
  --sync-supabase \
  --output runs/inference/<run_code>
```

## 11. Variables de entorno

No se deben hardcodear credenciales.

`.env` local:

```text
SUPABASE_URL=
SUPABASE_SERVICE_ROLE_KEY=
SUPABASE_STORAGE_BUCKET_RAW=raw-photos
SUPABASE_STORAGE_BUCKET_NORMALIZED=normalized-photos
SUPABASE_STORAGE_BUCKET_PACKSHOTS=packshots
```

Para una app cliente, no usar `SERVICE_ROLE_KEY`. Esa llave debe quedarse solo en backend/scripts controlados.

## 12. Decisiones importantes

### La tienda no debe ser una clase del modelo

La tienda es metadata. El modelo detecta productos; Supabase guarda en que tienda y exhibicion ocurrio la deteccion.

### El tipo de exhibicion tampoco debe ser una clase visual principal

Puede usarse como metadata para evaluar o filtrar resultados. Mas adelante podria entrenarse un clasificador de tipo de exhibicion, pero al inicio debe ser capturado por el operador.

### La foto debe pertenecer a una sesion

Sin sesion, se pierde contexto: tienda, fecha, exhibicion, operador y categoria. La sesion es la unidad natural para auditoria.

### Cada prediccion debe tener version de modelo

Sin versionado, no se puede comparar historico ni explicar por que una medicion cambio despues de reentrenar.

## 13. Orden de implementacion recomendado

1. Crear migraciones SQL de Supabase.
2. Crear templates locales `stores.csv`, `exhibition_types.csv`, `capture_sessions.csv`, `photos.csv`, `skus.csv`.
3. Crear modulo `src/facings/db/supabase_client.py`.
4. Crear script `sync_metadata_to_supabase.py`.
5. Crear script `upload_photos_to_supabase.py`.
6. Ajustar `normalize_photos.py` para producir `sha256`, ancho, alto y `photo_code`.
7. Ajustar pipeline para operar por `session_id`.
8. Insertar resultados de inferencia en `detections`, `sku_predictions`, `facing_counts` y `share_of_shelf`.

## 14. Primer alcance practico

Para manana, con las primeras fotos, el minimo necesario seria:

1. Tener creadas las tiendas en Supabase.
2. Tener catalogo inicial de tipos de exhibicion.
3. Crear una sesion de captura por tienda/exhibicion.
4. Subir fotos y registrar `photos`.
5. Guardar metadata aunque aun no haya modelo entrenado.

Con eso las fotos llegan ordenadas desde el primer dia y no toca reconstruir despues de donde salio cada imagen.
