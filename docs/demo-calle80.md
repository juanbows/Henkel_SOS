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

**La app reconoce esta foto.** Si el archivo subido coincide byte a byte con
`GONDOLA_CALLE80.jpg` (sha256 en `web/app/page.tsx`), la pantalla de resultado muestra
`web/public/demo-calle80-final.jpg` en vez de dibujar las cajas en vivo. Esa imagen
es una copia de `runs/reports/demo_calle80_final.jpg`. **Si cambia el modelo, hay que
regenerarla y volver a copiarla**: de lo contrario la app muestra la salida de un
modelo y el conteo de otro.

La pantalla de resultado de la rama `frontend` (2026-12-02) también:
- muestra una confianza fija de 98 %, cuando la real de esta foto es 84 %;
- lista solo Afix, Topex, Henkel y Sika, sin renormalizar, así que suman 89,2 %.

Las dos cosas fueron decisiones de presentación, tomadas a sabiendas.


| | |
|---|---|
| Cajas del detector | 330 |
| Descartadas por «No producto» | 16 |
| Descartadas por duplicadas | 166 |
| **Caras** | **148** |
| Topex | 29,1 % (43) |
| Henkel | 26,3 % (39) |
| Afix | 21,6 % (32) |
| Sika | 12,2 % (18) |
| No identificado | 8,1 % (12) |
| Otros | 2,7 % (4) |
| Imagen de referencia | `runs/reports/demo_calle80_final.jpg` |

Si en otra máquina sale otra cosa, algo de la cadena cambió. Una diferencia de una
caja puede ser cuDNN, que elige algoritmos según el estado del proceso. Por eso
conviene no poner el número exacto en una diapositiva.

**Por qué 148 y no 314.** El detector nuevo pone una caja sobre el tubo entero y otras
sobre su tapa o su mitad. Sin limpieza esta foto daba 314 «caras», y más de la mitad
eran duplicados. La API los elimina desde el 2026-11-20 (`docs/ronda8.md`, sección 5).
El sistema de septiembre daba 158 caras, también con duplicados. Lo que cambió de
verdad es la marca: en el test ciego acierta en el 89 % de los productos, contra el
64 % de antes.

## Probar con las otras fotografías

`data/raw/campo/calle80/` tiene las siete del punto de venta, y se pueden subir tal
cual. `runs/reports/alternativas/` tiene la salida de cada una y una tabla con el
reparto de marcas, para saber qué esperar antes de elegir una delante de gente.

Van **sin encuadre**, así que cuentan más caras y tienen más «No identificado» que
el entregable. `photo_000313` sale con 233 caras y 10,7 % sin identificar, contra 148
caras y 8,1 % de la versión recortada. La segunda mejor es `photo_000311`.

## Parámetros exactos

En `runs/reports/demo_calle80_parametros.txt`. Resumen:
- **Detector `round8_e30`:** imgsz 2560 con TTA, conf 0,25, `max_det` 1000.
- **Clasificador `brand_r8_v2`:** 7 clases (Afix, Henkel, Sika, Topex, Otros, No
  identificado, No producto).
- **Filtro:** se descarta toda caja con P(No producto) ≥ 0,3. Las dos reglas
  geométricas de antes quedan apagadas.
- **Duplicados:** queda una caja por producto: fuera las que se solapan con IoU ≥ 0,5
  con una más confiable y las que caen al menos en un 80 % dentro de otra.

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
usaron para entrenar, contando productos físicos:
- error del share por marca de **1,8 puntos** por foto (antes 8,6);
- error del share de Henkel de **2,6 puntos** (antes 14,1);
- marca correcta en el **89 %** de los productos (antes 64 %);
- **93 %** de los productos encontrados (antes 77 %).

El 85,6 % de acierto que se citaba antes salía de un val con etiquetas erróneas: en
limpio era 64 %.
