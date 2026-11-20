# Correr la demo de la calle 80

Todo lo necesario está en el repo. Con un clon limpio más `pip install` y
`npm install` se reproduce exactamente la imagen de la demostración.

Actualizado al 2026-11-20, con el sistema de la ronda 8. La versión de la
presentación de septiembre (158 caras, `round5_clean`) está en el historial de git,
en el commit `b68a791`.

## Inventario

| Archivo | Qué es |
|---|---|
| `runs/reports/GONDOLA_CALLE80.jpg` | La foto que se sube. Es `photo_000313` recortada a los tres estantes centrales. **No reguardarla ni editarla**: cambian los bytes, cambia lo que entra al modelo y el resultado se mueve. |
| `runs/reports/demo_calle80_final.jpg` | Lo que devuelve la aplicación sobre esa foto. |
| `runs/reports/demo_calle80_parametros.txt` | Los parámetros exactos y cómo regenerar la imagen. |
| `data/raw/campo/calle80/` | Las siete fotos originales del local, sin recortar. |
| `runs/reports/alternativas/` | La salida de cada una de las siete, con una tabla (`LEEME.md`). |

**Los modelos** los eligen `runs/detection/active_model.json` (detector `round8_e30`)
y `BRAND_CHECKPOINT_DIR` en `src/facings/app/api.py` (clasificador `brand_r8_v2`).
No hay alternativas que elegir: ganaron en el test ciego (ver `docs/ronda8.md`).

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

Las credenciales de Supabase no viajan en el repo: hay que copiarlas a mano desde la
máquina original. Sin ellas la API arranca, pero al guardar la captura responde 502.

## Correr `preparar_demo.py` con internet, antes del evento

No es opcional. El `best.pt` del clasificador guarda solo lo entrenado: la última
etapa y la cabeza, unos 30 MB. El resto del backbone ConvNeXt son pesos estándar de
timm que no están en el repositorio, unos 110 MB, y se descargan de HuggingFace la
primera vez que se carga el modelo.

Es decir: **el primer arranque de la API en una máquina nueva necesita internet.**
El script fuerza esa descarga y verifica que todo lo demás esté. Una vez que corrió
sin errores, la demostración funciona sin red.

También avisa si no hay GPU. En CPU la inferencia corre, pero mucho más lenta.

## Levantar la aplicación

Para la presentación se usa la aplicación **local**, no la de Vercel.
<https://henkel-sos.vercel.app> solo sirve la interfaz: sigue llamando a la API de la
máquina local, y Chrome pide permiso de acceso a la red local antes de dejarla. El
detalle está en `despliegue-vercel.md`.

Dos terminales:

```bash
python -m uvicorn facings.app.api:app --host 0.0.0.0 --port 8000
```

```bash
cd web && npm run dev
```

Se abre en <http://localhost:3000>.

`--host 0.0.0.0` no es opcional. Atado solo al loopback, un navegador que corre fuera
de ese entorno, como Windows sobre WSL, no llega a la API, y la pantalla de análisis
se queda esperando sin decir nada útil.

## La demo

1. Escribir el establecimiento, por ejemplo *Homecenter Calle 80*.
2. Elegir **`runs/reports/GONDOLA_CALLE80.jpg`** tal cual, sin recortar ni reguardar.
3. **Analizar góndola.** En GPU tarda unos 2 segundos con el modelo caliente y algo
   más la primera vez.

Se puede subir el mismo archivo tantas veces como haga falta: ensayar no quema el
intento. `persist_capture` reutiliza la fila de la foto en vez de rechazar la
segunda subida.

## Qué tiene que salir

| | |
|---|---|
| Cajas del detector | 330 |
| Descartadas por «No producto» | 16 |
| **Caras** | **314** |
| Topex | 34,4 % (108) |
| Henkel | 26,4 % (83) |
| Afix | 24,8 % (78) |
| Sika | 6,7 % (21) |
| No identificado | 6,1 % (19) |
| Otros | 1,6 % (5) |
| Imagen de referencia | `runs/reports/demo_calle80_final.jpg` |

Si en otra máquina sale otra cosa, algo de la cadena cambió. Una diferencia de una
caja puede ser cuDNN, que elige algoritmos según el estado del proceso. Por eso
conviene no poner el número exacto en una diapositiva.

**Por qué ahora salen 314 caras y antes 158.** El detector nuevo encuentra muchos más
productos reales. En el test ciego encuentra el 94 % de los productos que encontró
cualquiera de los dos detectores, contra el 72 % del anterior, y con más precisión.
Lo que suma son productos tapados, de lado o lejanos. Muchos de ellos van a «No
identificado», y está bien que así sea: abstenerse es el fallo conservador.

## Probar con las otras fotografías

`data/raw/campo/calle80/` tiene las siete del punto de venta, y se pueden subir tal
cual. `runs/reports/alternativas/` tiene la salida de cada una y una tabla con el
reparto de marcas, para saber qué esperar antes de elegir una delante de gente.

Van **sin encuadre**, así que cuentan más caras y tienen más «No identificado» que
el entregable. `photo_000313` sale con 456 caras y 9,6 % sin identificar, contra 314
caras y 6,1 % de la versión recortada. La segunda mejor es `photo_000311`.

## Parámetros exactos

En `runs/reports/demo_calle80_parametros.txt`. Resumen:
- **Detector `round8_e30`:** imgsz 2560 con TTA, conf 0,25, `max_det` 1000.
- **Clasificador `brand_r8_v2`:** 7 clases (Afix, Henkel, Sika, Topex, Otros, No
  identificado, No producto).
- **Filtro:** se descarta toda caja con P(No producto) ≥ 0,3. Las dos reglas
  geométricas de antes quedan apagadas.

## Si algo falla

**La pantalla se queda cargando.** La API no está corriendo, o se levantó sin
`--host 0.0.0.0`. A los 25 segundos la aplicación lo dice, y a los 120 vuelve sola a
la pantalla inicial.

**Error al guardar la captura.** Faltan las credenciales de Supabase en `.env`.

**La API no levanta sin internet.** No se corrió `preparar_demo.py` con red.

## Por qué el sistema está así

Contexto para quien no siguió el desarrollo. El detalle completo, con cifras, está en
`docs/ronda8.md`.

**Existe «No identificado».** Una buena parte de las caras de una góndola no tiene la
marca legible a la resolución del recorte. Sin esa clase, el modelo las repartía
entre las marcas conocidas e inflaba a un competidor mientras subrepresentaba al
cliente. Abstenerse dice «no sé» en lugar de acreditar la marca equivocada.

**Existe «No producto», y reemplaza a dos reglas.** Antes, el detector descartaba
las cajas anchas (cenefas, fichas de bandeja) y las chicas de baja confianza
(tapones de la fila de atrás). Las reglas se habían derivado a ojo y costaban el
11 % de los productos reales en el test ciego. Con un clasificador que aprendió qué
es un cartel, el filtro conserva el 97 % de los productos y el share mejora.

**Los números que se pueden defender** salen del test ciego de 8 fotos que nunca se
usaron para entrenar:
- error del share por marca de **1,8 puntos** por foto;
- error del share de Henkel de **2,0 puntos**;
- marca correcta en el **87 %** de los productos;
- precisión del **91 %** cuando el sistema nombra una marca.

El 85,6 % de acierto que se citaba antes salía de un val con etiquetas erróneas: en
limpio era 64 %.
