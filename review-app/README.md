# Henkel SOS — Revisión de estantes

App standalone para que ~5 personas sin cuenta de nada revisen crops del
detector. Cada decisión se guarda al instante en `crop_reviews_v2` (Supabase);
no hay estado local que se pueda perder.

## Qué se pregunta y por qué

Por cada imagen, dos preguntas:

1. **¿Lo del recuadro rojo es un producto?** — sí / no
2. Si es producto, **¿de qué marca?** — Henkel / Afix / Sika / Otros / **No se lee**

La primera es la que más vale. El detector se entrena con sus propias
pseudo-etiquetas, así que cada falso positivo suyo vuelve como ejemplo positivo
de "producto": literalmente se le enseña que un cartel de precio es un producto.
Los "no" de esta pregunta son lo que `clean_pseudo_labels.py` le resta.

**"No se lee" no es lo mismo que "Otros"** y por eso son botones distintos. El
34% de los productos revisados hasta ahora no tenía marca legible en el recorte.
Meterlos en "Otros" le enseñaría al clasificador que ilegible = competencia, que
es una afirmación distinta y falsa. "No se lee" es una abstención: no entrena
nada. "Otros" es la afirmación positiva de que se lee una marca y no es ninguna
de las tres.

## Decisiones de diseño

**La cola está ordenada por forma de la caja, no por confianza del modelo.**
Sobre las 3142 cajas ya revisadas, la confianza del detector no distingue nada
(4.7%-7.5% de falsos positivos en todas las bandas). La forma sí: las cajas
altas y angostas — tubos y cartuchos parados — son 2.8% falsos positivos, y las
anchas van de 24% a 73%. La cola son los 3024 crops más anchos, de mayor a
menor, así que las primeras que ve cada persona son las que más errores
contienen. Ver `facings.data.build_review_queue`.

**Se muestra el producto marcado dentro del estante, no el recorte pelado.** Un
parche de 40x60 de borde de cartón es indecidible incluso para una persona. La
posición en la góndola y los vecinos resuelven las dos preguntas.

**Cada persona elige un número del 1 al 5** y recibe su quinto de la cola, así
no repiten trabajo. Uno de cada 20 crops es de **control** y lo ven las cinco
personas: comparar esas respuestas es la única forma de detectar a alguien que
está marcando sistemáticamente mal, y van primeras en la cola para que ese
chequeo se pueda hacer a los ocho minutos y no después de horas de trabajo
posiblemente perdido.

## Desplegar en Vercel

1. [vercel.com](https://vercel.com) → "Add New Project" → repo `Henkel_SOS`.
2. **Root Directory**: `review-app` (el proyecto vive en un subdirectorio).
3. Framework Preset: Next.js (lo detecta solo).
4. Environment Variables — los valores reales están en el `.env` de la raíz:
   - `SUPABASE_URL`
   - `SUPABASE_SERVICE_ROLE_KEY`
5. Deploy. El link que da Vercel es el que se les pasa a las 5 personas.

Cada push a `main` que toque `review-app/` redespliega solo.

> La service-role key vive únicamente en el servidor (`app/api/review/route.ts`);
> el navegador nunca la recibe. Por eso la app necesita un host con servidor y no
> alcanza con subir archivos estáticos.

## Correr local

```bash
cd review-app
cp .env.local.example .env.local   # completar con las credenciales reales
npm install
npm run dev
```

## Regenerar la cola

```bash
python -m facings.data.build_review_queue --upload   # escribe public/items.json y sube las imágenes
```

## Levantar lo revisado

```bash
python -m facings.data.ingest_crop_reviews      # + reporte de acuerdo entre revisores
python -m facings.data.locate_reviewed_crops    # recalcula las cajas
scripts/train_round.sh round7 configs/detection_round7.yaml
```
