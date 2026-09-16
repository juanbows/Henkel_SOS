# Correr la demo de la calle 80 en otra máquina

Todo lo necesario está en el repo. Un clon limpio más `pip install` y `npm install`
alcanza para reproducir exactamente la imagen de la presentación.

## Inventario: qué es cada cosa

**La fotografía que se sube en la presentación**

| Archivo | Qué es |
|---|---|
| `runs/reports/GONDOLA_CALLE80.jpg` | La que se arrastra a la aplicación. Ya viene recortada a los tres estantes centrales de `photo_000313`. **No reguardarla ni editarla**: cambian los bytes, cambia lo que entra al modelo y el resultado se mueve. |

**Los dos clasificadores, y qué devuelve cada uno sobre esa fotografía**

| | Clasificador A (activo) | Clasificador B (alternativo) |
|---|---|---|
| Dónde | `runs/recognition/convnext_tiny_sku_embeddings/` | `runs/recognition/convnext_725_alternativo/` |
| Acierto en validación | **85,6 %** | 72,5 % |
| Error sobre las cuatro marcas reportadas | **5,8 puntos** | 8,6 puntos |
| Imagen que produce | `runs/reports/demo_calle80_final.jpg` | `runs/reports/demo_725.jpg` |
| Caras | 158 | 158 |
| Afix | 25,3 % | 24,7 % |
| Topex | 22,8 % | 25,3 % |
| Henkel | 22,8 % | 23,4 % |
| Sika | 13,9 % | 10,1 % |
| No identificado | 8,9 % | 7,6 % |
| Otros | 6,3 % | 8,9 % |

Los dos usan el **mismo detector, el mismo recorte y las mismas 158 cajas**. Lo
único que cambia es de qué color se pinta cada una.

**A es mejor sistema**: acierta trece puntos más y responde mejor si alguien sube
una fotografía distinta en vivo. **B es mejor en esta fotografía puntual**: A
pinta dos tubos topex perfectamente legibles como Sika, y B no. La métrica
agregada y la calidad de una sola imagen no coinciden acá, y por eso viajan los
dos en vez de una decisión tomada por otro.

Viene puesto **A**. Para cambiar a B:

```bash
cp runs/recognition/convnext_725_alternativo/best.pt \
   runs/recognition/convnext_tiny_sku_embeddings/best.pt
# reiniciar la API
```

Para volver a A: `git checkout runs/recognition/convnext_tiny_sku_embeddings/best.pt`

**El detector** no tiene alternativa ni decisión pendiente: es `round5_clean`, en
`runs/detect/runs/detection/round5_clean/weights/best.pt`, y lo apunta
`runs/detection/active_model.json`.

**Las otras seis fotografías del local** están en `fotos80/`, con la salida de
cada una y una tabla comparativa en `runs/reports/alternativas/`. Sirven si
alguien pide ver otra góndola. Ojo que van sin recortar, así que salen más sucias
que el entregable — el detalle está en `runs/reports/alternativas/LEEME.md`.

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

Para la presentación se usa la aplicación **local**, no la desplegada en Vercel.
Existe <https://henkel-sos.vercel.app>, pero ahí solo vive la interfaz: sigue
llamando a la API de la máquina local, y Chrome pide permiso de acceso a la red
local antes de dejarla. Un diálogo inesperado delante de gente no vale la pena.
El detalle está en `despliegue-vercel.md`.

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

## Probar con las otras fotografías

`fotos80/` tiene las siete del punto de venta y se pueden subir tal cual.
`runs/reports/alternativas/` tiene la salida de cada una con el clasificador
activo y una tabla con el reparto de marcas, para saber qué esperar antes de
elegir una delante de gente.

Van **sin encuadre**, así que salen más sucias que el entregable:
`photo_000313` aparece ahí con 222 caras y 14,4 % sin identificar, contra las 158
caras y 7,6 % de la versión recortada. La segunda mejor es `photo_000311`, con la
participación de Henkel más alta de las siete.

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

## Por qué el sistema está así

Contexto para quien no siguió el desarrollo, porque varias decisiones se ven
raras sin él.

**El clasificador tiene una clase «No identificado».** Un tercio de las caras de
una góndola no tiene la marca legible a la resolución del recorte. Sin esa clase
el modelo las repartía entre las marcas conocidas e inflaba a un competidor 2,7
veces mientras subrepresentaba al cliente 2,5. Abstenerse es el fallo conservador:
dice «no sé» en lugar de acreditar la marca equivocada.

**El detector descarta cajas anchas y cajas chicas de baja confianza.** Las dos
reglas salieron de revisar errores a ojo y están validadas contra 3.315 cajas
verificadas: juntas eliminan el 63 % de los falsos positivos confirmados y cuestan
el 4 % de los productos reales. Las cajas anchas son cenefas de estante y fichas
impresas de bandeja, que al llevar logo se contaban como caras de esa marca; las
chicas son los tapones de la fila de atrás asomando sobre el producto de adelante.

**Una tercera regla se probó y se tiró**, y vale la pena saberlo: separar por
saturación y textura se veía perfecta sobre una sola fotografía —productos en
49,9 contra 23,5 de los errores— y sobre el conjunto completo la separación se
invierte. Aplicada habría descartado el 29 % de los productos reales mientras la
imagen de la demostración quedaba impecable. Derivar una regla de una imagen y
validarla en esa misma imagen es como se llega ahí.

**Los números que se pueden defender.** El detector encuentra y conserva el 94 %
de los productos verificados, y dispara sobre el 23 % de los falsos positivos
verificados. El clasificador acierta 85,6 % sobre seis clases. Si hay que decir un
número en la presentación, el más sólido es el 94 % de detección; el de marca
conviene presentarlo aparte y con «No identificado» a la vista.
