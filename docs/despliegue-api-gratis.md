# Hospedar la API gratis: Hugging Face Spaces

El problema que resuelve: <https://henkel-sos.vercel.app> solo tiene la
interfaz. Llamaba a `http://localhost:8000`, así que únicamente funcionaba para
quien tuviera el proyecto corriendo en su propia máquina. Con la API en un Space,
el link funciona para cualquiera.

## Por qué Spaces y no otra cosa

**El dato que decide todo: la inferencia en CPU tarda ~11 s**, no minutos como
decía la documentación vieja. Medido sobre `GONDOLA_CALLE80.jpg` (3835x2020),
limitado a 2 hilos —lo que da el plan gratuito—, con el pipeline completo:

| | Detección | Clasificación | Total | Caras |
|---|---|---|---|---|
| GPU | 2,6 s | 6,7 s | 9,4 s | 158 |
| CPU, 2 hilos | 2,6 s | 6,6 s | 9,2 s | 158 |
| Contenedor Docker completo | | | 11 s | 158 |

**La RAM tampoco es un problema**, que suele ser lo que tumba estos planes:
medido dentro del contenedor con el tope de 16 GB del plan gratuito, se queda en
413 MB en reposo y hace pico en **976 MB** durante el análisis. Un 6 % del
límite; entraría hasta en un plan de 2 GB.

Mismo número de caras y mismo reparto por marca en los tres casos. **La GPU hace
falta para entrenar, no para servir.** Eso abre la puerta a cualquier plan
gratuito sin GPU, y descarta la fragilidad de un túnel a Colab.

Lo que se descartó y por qué:

- **Vercel**: 250 MB por función contra 1,2 GB solo de torch. No es configurable.
- **Render gratuito**: 512 MB de RAM, insuficiente para torch más los modelos.
- **Colab o Kaggle con túnel**: sí dan GPU gratis, pero la sesión se corta y la
  URL cambia cada vez. Inservible para un link que se reparte.
- **Fly.io, Railway**: ya piden tarjeta.

Spaces da 2 vCPU y 16 GB de RAM gratis, URL fija y permanente, y no tiene tope de
250 MB. Se duerme a las 48 h sin uso y despierta en el primer request.

## Desplegar

1. Crear cuenta gratuita en <https://huggingface.co>.
2. Sacar un token **de tipo Write** en <https://huggingface.co/settings/tokens>.
3. Pegarlo en `.env` (que no se sube a git) como `HF_TOKEN=hf_...`.
4. Correr:

```bash
python scripts/desplegar_api_hf.py
```

Crea el Space, carga las credenciales de Supabase como secretos y sube el
Dockerfile y los modelos. La primera construcción tarda unos 10 minutos.

El script imprime al final los tres comandos para apuntar el frontend de Vercel
a la URL del Space y volver a desplegarlo.

## Qué se sube y qué no

Solo lo que la API necesita para servir: `src/`, el detector (19 MB), la cabeza
del clasificador (28 KB) y su `classes.json`. **No** viajan las fotos, los
recortes, los datasets ni las credenciales.

Las credenciales van como *secretos del Space*: quedan como variables de entorno
del contenedor, no en el repositorio del Space. Aun así, ojo con esto: **el
endpoint queda público**, así que cualquiera que tenga la URL puede subir una
foto y esa captura se guarda en tu Supabase. Si eso molesta, el Space se puede
poner privado desde su configuración, o quitarle los secretos para que analice
sin guardar.

## El beneficio secundario

Con la API en HTTPS desaparece el aviso de permiso de red local que describe
`despliegue-vercel.md`. Ese aviso existía porque una página HTTPS llamaba a
`http://localhost`. De HTTPS a HTTPS no hay nada que autorizar, y el link
funciona al primer intento.

## La imagen de Docker

`deploy/huggingface/Dockerfile`, 2,87 GB construida. Instala torch en su variante
**CPU** (`+cpu`), que es una fracción de la de CUDA, y baja el backbone ConvNeXt
durante la construcción y no en el primer request — importante porque el Space se
duerme y el despertar no puede quedar esperando 110 MB de descarga.

Se puede probar en local antes de subirlo:

```bash
docker build -f deploy/huggingface/Dockerfile -t henkel-sos-api .
docker run --rm -p 7860:7860 --env-file .env henkel-sos-api
curl -X POST http://localhost:7860/api/captures \
  -F "store_name=Prueba" -F "photo=@runs/reports/GONDOLA_CALLE80.jpg"
```

Verificado así en septiembre, con los modelos de entonces: 158 caras, idéntico
a la GPU. Con los modelos actuales tiene que dar lo de `demo-calle80.md` (314
caras); en CPU no está medido todavía.

## Para la presentación, seguí usando local

Esto no cambia lo que dice `demo-calle80.md`. Un Space dormido tarda en
despertar, y depende del wifi de la sala. Para el evento, `npm run dev` contra la
API local sigue siendo lo que garantiza el resultado.
