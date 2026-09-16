# Correr la demo de la calle 80 en otra máquina

Todo lo necesario está en el repo. Un clon limpio más `pip install` y `npm install`
alcanza para reproducir exactamente la imagen de la presentación.

## Puesta en marcha

```bash
git clone https://github.com/juanbows/Henkel_SOS.git
cd Henkel_SOS

python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

cp .env.example .env          # completar con las credenciales de Supabase
cp web/.env.local.example web/.env.local

cd web && npm install && cd ..

python scripts/preparar_demo.py
```

Las credenciales de Supabase no viajan en el repo y hay que copiarlas a mano
desde la máquina original. Sin ellas la API arranca pero falla al guardar la
captura con un 502.

## Correr `preparar_demo.py` con internet, antes del evento

No es opcional y conviene hacerlo con tiempo. El `best.pt` del clasificador pesa
27 KB porque guarda **solo la cabeza entrenada**: el backbone ConvNeXt son pesos
estándar de timm que no están en el repositorio y se descargan de HuggingFace la
primera vez que se carga el modelo, unos 110 MB.

Es decir: **el primer arranque de la API en una máquina nueva necesita internet.**
Si la sala del evento tiene el wifi lento o bloquea HuggingFace, la API no
levanta. El script fuerza esa descarga y después verifica que todo lo demás esté;
una vez que corrió sin errores, la demostración funciona sin red.

También avisa si no hay GPU. Sobre CPU la inferencia corre, pero mucho más lenta:
los 4 a 14 segundos se van a minutos, que en vivo es otra cosa.

## Levantar la aplicación

Dos terminales:

```bash
python -m uvicorn facings.app.api:app --host 0.0.0.0 --port 8000
```

```bash
cd web && npm run dev
```

Se abre en <http://localhost:3000>.

`--host 0.0.0.0` no es opcional. Atado solo al loopback, un navegador que corre
fuera de ese entorno —Windows sobre WSL, por ejemplo— no llega a la API y la
pantalla de análisis se queda esperando sin decir nada útil.

## La demo

1. Escribir el establecimiento (por ejemplo *Homecenter Calle 80*).
2. Elegir **`runs/reports/GONDOLA_CALLE80.jpg`**, tal cual, sin recortar ni
   reguardar. Cualquier reexportación cambia los bytes, cambia lo que entra al
   modelo y el resultado se mueve.
3. **Analizar góndola**. Tarda entre 4 y 14 segundos según si el modelo ya está
   caliente.

Se puede subir el mismo archivo tantas veces como haga falta: ensayar no quema el
intento. `persist_capture` reutiliza la fila de la fotografía en vez de rechazar
la segunda subida.

## Qué tiene que salir

`runs/reports/demo_calle80_final.jpg` es lo que la aplicación devuelve con el
clasificador activo. Si en la otra máquina sale otra cosa, algo de la cadena
cambió.

| | Clasificador activo (85,6 %) | Alternativo (72,5 %) |
|---|---|---|
| Caras | 158 | 158 |
| Afix | 25,3 % | 24,7 % |
| Topex | 22,8 % | 25,3 % |
| Henkel | 22,8 % | 23,4 % |
| Sika | 13,9 % | 10,1 % |
| No identificado | 8,9 % | 7,6 % |
| Otros | 6,3 % | 8,9 % |
| Imagen de referencia | `demo_calle80_final.jpg` | `demo_725.jpg` |

## Los dos clasificadores, y por qué están los dos

El activo acierta **85,6 %** contra 72,5 % del alternativo, y sobre las cuatro
marcas que el reporte nombra su error cae de 8,6 a 5,8 puntos. Es mejor sistema y
responde mejor si alguien sube una fotografía distinta en vivo.

El alternativo gana en **esta fotografía puntual**: el activo pinta dos tubos
topex perfectamente legibles como Sika, y el alternativo no. Métrica agregada y
calidad de una sola imagen no coinciden acá, y la decisión no es obvia.

Para cambiar al alternativo:

```bash
cp runs/recognition/convnext_725_alternativo/best.pt \
   runs/recognition/convnext_tiny_sku_embeddings/best.pt
# y reiniciar la API
```

Para volver:

```bash
git checkout runs/recognition/convnext_tiny_sku_embeddings/best.pt
```

## Probar con las otras fotografías

`fotos80/` tiene las siete del punto de venta y se pueden subir tal cual, sin
normalizar ni recortar. `runs/reports/alternativas/` tiene la salida de cada una
con el modelo activo, más una tabla con el reparto de marcas, para saber qué
esperar antes de elegir una en vivo.

Dos advertencias sobre esas alternativas. Van **sin encuadre**, así que salen más
sucias que el entregable: `photo_000313` aparece ahí con 222 caras y 14,4 % sin
identificar, contra las 158 caras y 7,6 % de la versión recortada. Y cuatro de las
siete tienen bastante cartelería de marca y bandejas con ficha impresa, que el
sistema cuenta como caras; en esas la fracción no identificada pasa del 25 %.

La segunda mejor es `photo_000311`, con la participación de Henkel más alta.

## Parámetros exactos

En `runs/reports/demo_calle80_parametros.txt`. Resumen:

- Detector `round5_clean`, imgsz 2560, conf 0,25, `max_det` 1000
- Descarte por ancho ≥ 1,4 y por confianza < 0,65 en cajas menores a 12 000 px
- Clasificador de seis clases: Henkel, Afix, Sika, Topex, Otros, No identificado

La fotografía ya viene recortada a los tres estantes centrales; el encuadre no es
un paso que haya que repetir.

## Si algo falla

**La pantalla se queda cargando.** La API no está corriendo, o se levantó sin
`--host 0.0.0.0`. A los 25 segundos la aplicación lo dice y a los 120 vuelve sola
a la pantalla inicial.

**Error al guardar la captura.** Faltan las credenciales de Supabase en `.env`.

**El conteo da 157 o 159 en vez de 158.** Es cuDNN eligiendo algoritmos según el
estado del proceso, y afecta a una caja que queda justo en el umbral. Dentro de un
mismo proceso de la API el resultado es estable; entre procesos puede moverse una
unidad. Conviene no poner el número exacto en la diapositiva.
