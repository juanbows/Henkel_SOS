# Alojar la API gratis para siempre: Oracle Cloud Always Free

Alternativa a `deploy/huggingface/` (ese camino quedó bloqueado: Spaces con
Docker dejó de ser gratis, pide suscripción PRO). Esta VM no tiene ese techo
ni fecha de vencimiento — es la promoción Always Free de Oracle, no una
prueba gratuita.

Usa el mismo `deploy/huggingface/Dockerfile` sin tocarlo (es un Dockerfile
genérico, nada ahí es específico de Hugging Face salvo el puerto 7860, que
sigue sirviendo igual) y le agrega Caddy adelante para HTTPS automático — sin
eso, el navegador bloquea que la página HTTPS de Vercel le hable a un backend
en HTTP plano.

## Lo que tenés que hacer vos (no se puede automatizar desde acá)

**1. Crear la cuenta de Oracle Cloud** en <https://signup.oraclecloud.com/>.
Casi siempre pide una tarjeta para verificar identidad — no te cobra nada
salvo que decidas pasarte a un plan pago después.

**2. Crear la instancia (Always Free):**
- Menú → *Compute* → *Instances* → *Create Instance*.
- **Image**: Ubuntu (la más reciente disponible como Always Free).
- **Shape**: `VM.Standard.A1.Flex` (ARM, hasta 4 OCPU / 24 GB — de sobra) o
  `VM.Standard.E2.1.Micro` (x86, más chica) — ambas están en el tier Always
  Free. Con A1.Flex alcanza con 2 OCPU / 12 GB, la mitad del máximo gratis.
- Guardá la clave SSH que te ofrece generar, o subí la tuya.
- Anotá la **IP pública** que le asigna al crearla.

**3. Abrir los puertos 80 y 443** — esto es lo que más gente se olvida y
después no entiende por qué no conecta:
- *Networking* → *Virtual Cloud Networks* → tu VCN → la *Subnet* de la
  instancia → *Security Lists* → la lista default → *Add Ingress Rules*.
- Agregar dos reglas, *Source* `0.0.0.0/0`, *Destination Port Range* `80` y
  `443` (una regla por puerto), protocolo TCP.

**4. Conectarte por SSH** y clonar el repo:

```bash
ssh ubuntu@<IP_PUBLICA>
git clone https://github.com/juanbows/Henkel_SOS.git
cd Henkel_SOS
cp .env.example .env   # completar con las credenciales de Supabase
```

## Lo que sí automatiza `setup_vm.sh`

Una vez conectado y con el `.env` cargado:

```bash
cd deploy/oracle
./setup_vm.sh
```

Hace, en orden:
1. Instala Docker si hace falta.
2. Abre 80/443 en el firewall *de la VM* (firewalld o ufw, según la imagen)
   — es un paso aparte de la Security List del punto 3: esa la abre Oracle a
   nivel red, esta la abre el sistema operativo de adentro, y hacen falta
   las dos.
3. Detecta la IP pública de la VM y arma un hostname en
   `<ip-con-guiones>.sslip.io` — resuelve a esa misma IP sin tener que
   comprar un dominio.
4. Levanta `docker compose`: la API (mismo Dockerfile de siempre) + Caddy,
   que saca un certificado Let's Encrypt real para ese hostname y lo
   renueva solo.

Al final imprime la URL pública, algo como
`https://141-147-XX-XX.sslip.io`. Probarla:

```bash
curl https://<esa-url>/health
```

## Apuntar el frontend de Vercel

Igual que hubiera sido con Hugging Face, solo cambia la URL:

```bash
cd web
vercel env rm NEXT_PUBLIC_API_BASE_URL production --yes
printf 'https://<esa-url>' | vercel env add NEXT_PUBLIC_API_BASE_URL production
vercel deploy --prod
```

Y agregar el origen de Vercel a `CORS_EXTRA_ORIGINS` en el `.env` de la VM
(`src/facings/app/api.py` ya lo lee), después `docker compose restart api`.

## Redesplegar después de un cambio

```bash
git pull
cd deploy/oracle
./setup_vm.sh   # reconstruye y reinicia; sslip.io no cambia si la IP no cambió
```

## Diferencias con el camino de Hugging Face

| | Hugging Face Spaces | Oracle Cloud |
|---|---|---|
| Costo | requiere PRO ($9/mes) para Docker | gratis para siempre |
| Setup | un script, unos minutos | cuenta + VM + firewall a mano, después un script |
| Quién administra el servidor | Hugging Face | vos (parchear el SO, reiniciar si se cae, etc.) |
| Se duerme sin uso | sí, a las 48 h | no, corre siempre |

## Para la presentación de Calle 80

No cambia nada — sigue usándose la API local, según
`docs/demo-calle80.md`. Esto es solo para que
<https://henkel-sos.vercel.app> funcione con un backend real para cualquiera,
en cualquier momento.
