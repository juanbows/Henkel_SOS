# Henkel SOS

Proyecto local para deteccion de facings, reconocimiento de SKU y calculo de share-of-shelf en gondolas de adhesivos/selladores.

> **Para correr la demostración de la calle 80**, que es lo que se muestra en
> la presentación: `docs/demo-calle80.md`. Tiene el inventario de qué es cada
> archivo, los dos clasificadores disponibles y cómo cambiar entre ellos.

La arquitectura propuesta separa el problema en tres capas:

1. Deteccion de facings/productos visibles con YOLO a alta resolucion.
2. Reconocimiento fino de SKU mediante embeddings y busqueda en galeria FAISS.
3. Logica de estante para conteos, filas, share-of-shelf y planograma.


## Entorno recomendado

- Windows 11 + WSL2.
- Ubuntu 22.04 o 24.04.
- Python 3.11.
- Driver NVIDIA instalado en Windows.
- PyTorch con CUDA dentro de WSL.
- Datos guardados dentro del filesystem Linux, no en `/mnt/c`, para mejor rendimiento.

## Instalacion local

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
```

Verificacion de GPU:

```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

## Estructura

```text
configs/                 Configs de entrenamiento e inferencia
data/                    Datos locales, ignorados por Git
docs/                    Documentos tecnicos del proyecto
notebooks/               Exploracion y analisis de errores
src/facings/             Codigo fuente del paquete
tests/                   Pruebas automatizadas
runs/                    Salidas de experimentos, ignoradas por Git
```

## Datos

Los datos no se versionan en Git. La estructura esperada es:

```text
data/raw/photos/         Fotos reales de gondola
data/raw/packshots/      Referencias limpias de SKU
data/interim/            Exports CVAT y crops temporales
data/processed/          Datasets convertidos para entrenamiento
data/splits/             Splits train/val/test
```

Para entrenar en otra maquina, sincronizar `data/`, `configs/` y el codigo del repositorio. Los artefactos pesados de modelos deben guardarse fuera de Git o en un registry/storage separado.

## Flujo inicial

1. Anotar fotos en CVAT y exportar COCO.
2. Convertir anotaciones a formato YOLO.
3. Entrenar detector de facings.
4. Generar crops validados.
5. Entrenar embeddings de SKU.
6. Construir galeria FAISS.
7. Ejecutar inferencia y reporte de conteos.

Ver detalles tecnicos en `docs/propuesta-modelo-facings-wsl-rtx4060.md`.
