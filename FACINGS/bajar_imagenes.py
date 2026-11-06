#!/usr/bin/env python3
"""
bajar_imagenes.py — descarga las fotos de los 133 SKU desde el CDN de Homecenter.

La URL de la imagen se arma sola con el código del producto:

    https://media.falabella.com/sodimacCO/<codigo>/<transformacion>

Los sufijos _01, _1, _2 ... son los ángulos adicionales de la misma ficha.
El script prueba varios por código y guarda los que existan.

Uso:
    pip install requests openpyxl pillow
    python bajar_imagenes.py SKU_HENKEL.xlsx SKUS_DE_LA_COMPETENCIA.xlsx

Sale:
    galeria/henkel/<codigo>/<codigo><sufijo>.webp
    galeria/competencia/<codigo>/...
    reporte_descarga.csv     qué se bajó, con tamaño en píxeles
    sin_imagen.txt           códigos sin ninguna foto: revísalos a mano

Verifiqué el patrón contra la ficha del 493218 (Pattex No Más Clavos 290 g).
Debería servir para todos, pero si un lote entero sale vacío revisa que el CDN
no haya cambiado el formato de la transformación — está en la constante TRANS.
"""

import csv, io, re, sys, time, unicodedata
from pathlib import Path

import requests
from openpyxl import load_workbook

try:
    from PIL import Image
except ImportError:
    Image = None

CDN = "https://media.falabella.com/sodimacCO"
TRANS = "w=1500,h=1500,f=webp,fit=contain,q=90"
TRANS_ALT = "w=1036,h=832,f=webp,fit=contain,q=85"   # la que trae la ficha por defecto
SUFIJOS = ["", "_01", "_1", "_2", "_3", "_4"]
PAUSA = 0.3
MIN_BYTES = 6000        # por debajo de esto suele ser un placeholder gris


def leer_codigos(ruta):
    """Códigos limpios y sin repetir. Ojo: un valor trae espacio duro (\\xa0)."""
    ws = load_workbook(ruta, read_only=True).active
    vistos, salida = set(), []
    for fila in ws.iter_rows(values_only=True):
        if not fila or fila[0] is None:
            continue
        cod = re.sub(r"\D", "", unicodedata.normalize("NFKC", str(fila[0])).strip())
        if cod and cod not in vistos:
            vistos.add(cod)
            salida.append(cod)
    return salida


def pedir(ses, url):
    try:
        r = ses.get(url, timeout=25)
    except requests.RequestException:
        return None
    if r.status_code == 200 and len(r.content) >= MIN_BYTES:
        return r.content
    return None


def medidas(datos):
    if not Image:
        return ""
    try:
        im = Image.open(io.BytesIO(datos))
        return f"{im.width}x{im.height}"
    except Exception:
        return ""


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 1

    grupos = {}
    for ruta in argv[1:]:
        grupo = "henkel" if "HENKEL" in Path(ruta).name.upper() else "competencia"
        for cod in leer_codigos(ruta):
            grupos.setdefault(cod, grupo)

    print(f"{len(grupos)} códigos únicos\n")
    ses = requests.Session()
    ses.headers.update({
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/125.0 Safari/537.36",
        "Referer": "https://www.homecenter.com.co/",
    })

    filas, sin_imagen = [], []
    for i, (cod, grupo) in enumerate(sorted(grupos.items()), 1):
        destino = Path("galeria") / grupo / cod
        bajadas = 0

        for suf in SUFIJOS:
            datos = pedir(ses, f"{CDN}/{cod}{suf}/{TRANS}")
            if datos is None and suf == "":
                datos = pedir(ses, f"{CDN}/{cod}/{TRANS_ALT}")   # reintento
            if datos is None:
                if suf == "":
                    continue      # sin principal, igual probamos los ángulos
                break             # los sufijos van seguidos: al primer hueco, corta

            destino.mkdir(parents=True, exist_ok=True)
            archivo = destino / f"{cod}{suf or '_00'}.webp"
            archivo.write_bytes(datos)
            filas.append({"codigo": cod, "grupo": grupo, "archivo": str(archivo),
                          "bytes": len(datos), "medidas": medidas(datos)})
            bajadas += 1
            time.sleep(PAUSA)

        estado = f"{bajadas} img" if bajadas else "SIN IMAGEN"
        print(f"[{i:3}/{len(grupos)}] {cod:<9} {grupo:<12} {estado}")
        if not bajadas:
            sin_imagen.append(cod)

    with open("reporte_descarga.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["codigo", "grupo", "archivo", "bytes", "medidas"])
        w.writeheader()
        w.writerows(filas)

    if sin_imagen:
        Path("sin_imagen.txt").write_text("\n".join(sin_imagen), encoding="utf-8")

    print(f"\n{len(filas)} imágenes en galeria/ · {len(sin_imagen)} códigos sin foto")
    if sin_imagen:
        print("Los de sin_imagen.txt pueden estar descontinuados o ser exclusivos de tienda.")
    print("\nOjo: estas fotos son de estudio. Antes de entrenar el clasificador hay que "
          "pasarlas por la aumentación que simula góndola, o el modelo no las va a "
          "reconocer en el estante.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
