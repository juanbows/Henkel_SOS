#!/usr/bin/env bash
# Deja la API corriendo en HTTPS sobre una VM Always Free de Oracle Cloud.
# Correr DENTRO de la VM, ya con el repo clonado y .env cargado. Idempotente:
# se puede volver a correr despues de un git pull para redesplegar.
#
# Lo que NO hace, porque no se puede desde adentro de la VM: crear la cuenta
# de OCI, la instancia, ni abrir el puerto 80/443 en la Security List de la
# subred -- eso es en la consola de OCI, ver README.md de esta carpeta.
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -f ../../.env ]; then
  echo "Falta .env en la raiz del repo (credenciales de Supabase). Copialo antes de seguir." >&2
  exit 1
fi

# --- Swap, si la RAM es chica (shape E2.1.Micro: 1 GB) --------------------
# El pico medido del pipeline es ~976 MB solo para el proceso -- en una VM de
# 1 GB no queda margen para el SO, Docker y Caddy. Un archivo de swap de 4 GB
# en disco (que sobra, el boot volume trae ~47 GB) absorbe ese pico. Mas lento
# que RAM real si efectivamente se usa, pero para una demo de baja frecuencia
# es un intercambio razonable -- no es una VM bajo carga sostenida.
RAM_MB="$(free -m | awk '/^Mem:/{print $2}')"
if [ "$RAM_MB" -lt 3072 ] && [ ! -f /swapfile ]; then
  echo "RAM total: ${RAM_MB} MB -- de menos de 3 GB, agregando 4 GB de swap..."
  sudo fallocate -l 4G /swapfile || sudo dd if=/dev/zero of=/swapfile bs=1M count=4096
  sudo chmod 600 /swapfile
  sudo mkswap /swapfile
  sudo swapon /swapfile
  grep -q '/swapfile' /etc/fstab || echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null
  echo "Swap activo: $(swapon --show --noheadings | awk '{print $3}')"
fi

# --- Docker, si no esta ---------------------------------------------------
if ! command -v docker &>/dev/null; then
  echo "Instalando Docker..."
  curl -fsSL https://get.docker.com | sh
  sudo usermod -aG docker "$USER"
  echo "Docker instalado. Si este es el primer install en esta sesion de SSH,"
  echo "puede hacer falta reconectar (el grupo 'docker' recien se aplica en un login nuevo)."
fi

# --- Firewall del sistema operativo -----------------------------------
# La Security List de OCI se abre a mano en la consola (ver README); esto es
# aparte, el firewall DENTRO de la VM, que en las imagenes de Oracle Linux
# viene activo por defecto y bloquea igual aunque la Security List permita.
if command -v firewall-cmd &>/dev/null; then
  sudo firewall-cmd --permanent --add-port=80/tcp --add-port=443/tcp
  sudo firewall-cmd --reload
elif command -v ufw &>/dev/null && sudo ufw status | grep -q "Status: active"; then
  sudo ufw allow 80/tcp
  sudo ufw allow 443/tcp
fi

# --- Hostname publico via sslip.io, sin comprar dominio -----------------
# sslip.io resuelve <ip-con-guiones>.sslip.io a esa misma IP, asi que Caddy
# puede sacar un certificado Let's Encrypt real sin que haya un dominio de por
# medio.
IP="$(curl -fsSL -H 'Authorization: Bearer Oracle' \
        http://169.254.169.254/opc/v2/vnics/ 2>/dev/null \
        | grep -o '"publicIp" *: *"[^"]*"' | head -1 | grep -o '[0-9.]*' \
     || curl -fsSL ifconfig.me)"
if [ -z "$IP" ]; then
  echo "No se pudo detectar la IP publica. Pasala a mano: CADDY_HOSTNAME=x.x.x.x.sslip.io $0" >&2
  exit 1
fi
HOSTNAME_SSLIP="${IP//./-}.sslip.io"
echo "IP publica: $IP"
echo "Hostname:   $HOSTNAME_SSLIP"
export CADDY_HOSTNAME="$HOSTNAME_SSLIP"
echo "CADDY_HOSTNAME=$HOSTNAME_SSLIP" > .env.caddy

# --- Build y arranque -----------------------------------------------------
docker compose --env-file .env.caddy up -d --build

echo
echo "Listo. Una vez que el build termine (unos minutos la primera vez):"
echo "  API publica: https://$HOSTNAME_SSLIP"
echo "  Salud:       curl https://$HOSTNAME_SSLIP/health"
echo
echo "Logs: docker compose logs -f"
