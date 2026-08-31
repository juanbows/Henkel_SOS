# Henkel SOS — Revisión de crops

Herramienta standalone para que alguien sin cuenta de ningún tipo confirme o
corrija las 1,992 sugerencias del bucket `predicted` del reconocedor de marca
(Sika/Sista/Afix/Topex/Pattex/Soudal/Pega Stic). Cada decisión se guarda al
toque en la tabla `crop_reviews` de Supabase — no hay estado local que se
pueda perder.

## Cómo funciona

- `public/items.json`: lista estática de los 1,992 crops (id, SKU sugerido,
  score de FAISS) — no tiene las imágenes, solo referencias.
- Las imágenes (recortes + fotos de referencia) están en el bucket público
  de Supabase Storage `review-crops` (`crops/<id>.jpg`, `refs/<sku>.jpg`).
- `app/api/review/route.ts`: la única parte del lado del servidor. `GET`
  devuelve qué crops ya se revisaron (para no repetirlos entre visitas o
  revisores distintos); `POST` guarda una decisión. Usa la service-role key
  de Supabase, que nunca llega al navegador.
- `app/page.tsx`: la interfaz — sin login, sin estado que dependa de la
  cuenta de nadie.

## Desplegar en Vercel

1. Entrá a [vercel.com](https://vercel.com) con tu cuenta y "Add New Project".
2. Elegí el repo `Henkel_SOS` de GitHub.
3. **Root Directory**: cambiala a `review-app` (el proyecto vive en un
   subdirectorio del repo, no en la raíz).
4. Framework Preset: Next.js (debería detectarlo solo).
5. En "Environment Variables" agregá las dos del archivo `.env.local.example`
   con los valores reales:
   - `SUPABASE_URL`
   - `SUPABASE_SERVICE_ROLE_KEY`
6. Deploy. Cada push mío a `main` que toque `review-app/` se redeploya solo.

## Correr local

```bash
cd review-app
cp .env.local.example .env.local   # completar con las credenciales reales
npm install
npm run dev
```
