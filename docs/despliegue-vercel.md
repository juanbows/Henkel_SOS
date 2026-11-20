# El despliegue de Vercel: qué es y qué no

<https://henkel-sos.vercel.app>

Proyecto `juanbows-projects/henkel-sos`. Se despliega desde `web/` con
`vercel deploy --prod`, no desde GitHub: el repositorio es privado y la app de
Vercel no tiene acceso, así que no hay despliegue automático al hacer push.

> **Actualizado:** la API ya no tiene por qué correr en local. Se puede
> hospedar gratis en Hugging Face Spaces — ver `despliegue-api-gratis.md`. Con
> eso el link funciona para cualquiera y desaparece el aviso de permiso de red
> local que se describe más abajo. Lo que sigue explica por qué Vercel no puede
> con el backend, que no cambió.

## Lo que está en Vercel es solo la interfaz

**El backend de inferencia no puede correr ahí, y no es cuestión de configurarlo
mejor.** Las funciones de Vercel tienen un tope de 250 MB descomprimidos; solo
PyTorch pesa 1,2 GB, y los modelos suman otros 458 MB. Además no hay GPU: la
inferencia pasaría de 4-14 segundos a varios minutos, por encima del tiempo
máximo de ejecución de una función.

Por eso la página desplegada llama a `http://localhost:8000` — es decir, a la
API corriendo **en la máquina de quien abre el link**. El link no lleva un
servicio adentro: lleva la interfaz, y la interfaz busca el motor en la máquina
local.

## Consecuencia práctica

| Quién abre el link | Qué ve |
|---|---|
| Alguien con la API corriendo en su máquina | La aplicación completa, funcionando |
| Cualquier otra persona | «No se pudo conectar con la API en http://localhost:8000» |

No sirve para repartirlo a gente que no tiene el proyecto instalado. Para eso
haría falta hospedar la API en una máquina con GPU y dirección pública —
Modal, RunPod, o un servidor propio — que es un trabajo aparte.

## El permiso del navegador

Verificado de punta a punta contra el despliegue real en septiembre, con los
modelos de entonces: subiendo `runs/reports/GONDOLA_CALLE80.jpg` devolvía 158
caras, idéntico a la API local. Con los modelos actuales debe devolver lo que
documenta `demo-calle80.md` (314 caras).

Pero hay un paso extra que en local no existe. Chrome bloquea que una página
pública HTTPS hable con `localhost` hasta que el usuario lo autoriza: aparece un
aviso de acceso a la red local y hay que darle **Permitir**. Sin ese clic, la
petición ni siquiera sale del navegador, y el mensaje de error que se ve es el
genérico de conexión, que no explica el motivo real.

**Para la presentación conviene usar `npm run dev` en <http://localhost:3000>**,
como dice `demo-calle80.md`. De localhost a localhost no hay aviso de permiso, y
un diálogo inesperado delante de gente es un riesgo que no hace falta correr. El
despliegue de Vercel es para tener la interfaz en una URL, no para el evento.

## CORS

`src/facings/app/api.py` ya trae `https://henkel-sos.vercel.app` en
`CORS_ORIGINS`. Para sumar otro origen sin tocar código:

```bash
CORS_EXTRA_ORIGINS=https://otro.example.com python -m uvicorn facings.app.api:app --host 0.0.0.0 --port 8000
```

## Volver a desplegar

```bash
cd web && vercel deploy --prod
```

`NEXT_PUBLIC_API_BASE_URL` está cargada como variable del proyecto en Vercel
(production, preview y development) con valor `http://localhost:8000`. Next.js
la incrusta en el bundle **en tiempo de compilación**, así que cambiarla exige
volver a desplegar; no basta con editarla en el panel.

## El otro proyecto en Vercel

`henkel-sos-review` (<https://henkel-sos-review.vercel.app>) es la aplicación de
revisión de recortes, y es distinta: esa sí es autónoma, no necesita nada
corriendo en local porque habla directo con Supabase.
