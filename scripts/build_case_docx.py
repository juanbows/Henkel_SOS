"""Genera el caso de buenas prácticas en Word con formato APA 7.

APA 7 profesional: Times New Roman 12, interlineado doble, márgenes de 2,54 cm,
número de página en el encabezado, títulos por niveles, tablas con el número
arriba, el título en cursiva y la nota debajo, y referencias con sangría francesa.

El guardado no usa doc.save(ruta) directamente: sobre el sistema de archivos de
WSL esa escritura dejó una vez un archivo del tamaño correcto pero lleno de ceros,
que Word rechaza como dañado. Se serializa en memoria, se escribe con fsync y se
verifica contra el disco, de modo que un fallo así aborta el script en vez de
entregar un archivo ilegible.
"""

from __future__ import annotations

import io
import os
import zipfile
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

OUT = Path("docs/entregables/Caso_Buenas_Practicas_Henkel_SOS.docx")
FONT = "Times New Roman"


# --------------------------------------------------------------- utilidades
def set_cell_border(cell, top: int | None = None, bottom: int | None = None) -> None:
    """Solo líneas horizontales: APA no usa cuadrícula en las tablas."""
    tcPr = cell._tc.get_or_add_tcPr()
    borders = OxmlElement("w:tcBorders")
    for edge, size in (("top", top), ("bottom", bottom)):
        if size is None:
            continue
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), str(size))
        el.set(qn("w:color"), "000000")
        borders.append(el)
    tcPr.append(borders)


def add_page_number(section) -> None:
    """Campo PAGE a la derecha del encabezado. Tres runs: begin, instrucción, end."""
    p = section.header.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT

    begin = p.add_run()
    fld = OxmlElement("w:fldChar")
    fld.set(qn("w:fldCharType"), "begin")
    begin._r.append(fld)

    instr_run = p.add_run()
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    instr_run._r.append(instr)

    end = p.add_run()
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    end._r.append(fld_end)

    for run in (begin, instr_run, end):
        run.font.name = FONT
        run.font.size = Pt(12)


def style_doc(doc: Document) -> None:
    normal = doc.styles["Normal"]
    normal.font.name = FONT
    normal.font.size = Pt(12)
    pf = normal.paragraph_format
    pf.line_spacing = 2.0
    pf.space_after = Pt(0)
    pf.space_before = Pt(0)

    for sec in doc.sections:
        sec.top_margin = sec.bottom_margin = Cm(2.54)
        sec.left_margin = sec.right_margin = Cm(2.54)


def para(doc, text, *, indent=True, align=WD_ALIGN_PARAGRAPH.JUSTIFY, spacing=2.0,
         size=12, bold=False, italic=False, space_after=0):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.line_spacing = spacing
    p.paragraph_format.space_after = Pt(space_after)
    if indent:
        p.paragraph_format.first_line_indent = Cm(1.27)
    run = p.add_run(text)
    run.font.name = FONT
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    return p


def heading(doc, text, level=1):
    """APA: nivel 1 centrado y negrita; nivel 2 al margen y negrita."""
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 2.0
    p.paragraph_format.space_before = Pt(18 if level == 1 else 12)
    p.paragraph_format.keep_with_next = True
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER if level == 1 else WD_ALIGN_PARAGRAPH.LEFT
    run = p.add_run(text)
    run.font.name = FONT
    run.font.size = Pt(12)
    run.bold = True
    return p


def bullet(doc, text, numbered=False):
    p = doc.add_paragraph(style="List Number" if numbered else "List Bullet")
    p.paragraph_format.line_spacing = 2.0
    p.paragraph_format.left_indent = Cm(1.27)
    run = p.add_run(text)
    run.font.name = FONT
    run.font.size = Pt(12)
    return p


def table(doc, number, title, headers, rows, note, widths=None):
    para(doc, f"Tabla {number}", indent=False, align=WD_ALIGN_PARAGRAPH.LEFT,
         spacing=1.0, bold=True)
    para(doc, title, indent=False, align=WD_ALIGN_PARAGRAPH.LEFT,
         spacing=1.0, italic=True, space_after=6)

    t = doc.add_table(rows=1, cols=len(headers))
    t.alignment = WD_TABLE_ALIGNMENT.LEFT

    def fill(cell, text, *, bold=False):
        cell.text = ""
        p = cell.paragraphs[0]
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(3)
        r = p.add_run(text)
        r.font.name = FONT
        r.font.size = Pt(10)
        r.bold = bold

    for i, h in enumerate(headers):
        cell = t.rows[0].cells[i]
        fill(cell, h, bold=True)
        set_cell_border(cell, top=8, bottom=6)

    for row_i, row in enumerate(rows):
        cells = t.add_row().cells
        last = row_i == len(rows) - 1
        for i, value in enumerate(row):
            text = str(value)
            emphasised = text.startswith("**")
            fill(cells[i], text.strip("*"), bold=emphasised)
            if last:
                set_cell_border(cells[i], bottom=8)

    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)

    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(14)
    r = p.add_run("Nota. ")
    r.font.name, r.font.size, r.italic = FONT, Pt(10), True
    r2 = p.add_run(note)
    r2.font.name, r2.font.size = FONT, Pt(10)


def reference(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 2.0
    p.paragraph_format.left_indent = Cm(1.27)
    p.paragraph_format.first_line_indent = Cm(-1.27)
    r = p.add_run(text)
    r.font.name = FONT
    r.font.size = Pt(12)


def page_break(doc):
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def save_verified(doc, out: Path) -> None:
    buf = io.BytesIO()
    doc.save(buf)
    data = buf.getvalue()

    with open(out, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())

    disk = out.read_bytes()
    if disk[:2] != b"PK":
        raise SystemExit(f"Escritura fallida: firma {disk[:4]!r} en lugar de PK.")
    if disk != data:
        raise SystemExit(f"El disco difiere de lo generado ({len(disk)} vs {len(data)} bytes).")
    with zipfile.ZipFile(out) as z:
        damaged = z.testzip()
        if damaged is not None:
            raise SystemExit(f"Entrada corrupta en el zip: {damaged}")
        parts = len(z.namelist())
    print(f"-> {out.resolve()}")
    print(f"   {len(disk):,} bytes | firma PK | {parts} partes | zip íntegro")


# -------------------------------------------------------------------- cuerpo
def build() -> Document:
    doc = Document()
    style_doc(doc)
    add_page_number(doc.sections[0])

    # ---------------------------------------------------------- portada APA
    for _ in range(4):
        para(doc, "", indent=False)
    para(doc, "Medición de Participación en Anaquel Mediante Visión Computacional",
         indent=False, align=WD_ALIGN_PARAGRAPH.CENTER, bold=True)
    para(doc, "Del conteo manual no auditable a una medición reproducible con evidencia fotográfica",
         indent=False, align=WD_ALIGN_PARAGRAPH.CENTER, italic=True)
    para(doc, "", indent=False)
    para(doc, "Caso de Buenas Prácticas", indent=False, align=WD_ALIGN_PARAGRAPH.CENTER)
    para(doc, "Canal Ferretero · Categoría Adhesivos y Selladores", indent=False,
         align=WD_ALIGN_PARAGRAPH.CENTER)
    para(doc, "Henkel — operado por Eficacia", indent=False, align=WD_ALIGN_PARAGRAPH.CENTER)
    para(doc, "", indent=False)
    para(doc, "9 de septiembre de 2026", indent=False, align=WD_ALIGN_PARAGRAPH.CENTER)
    para(doc, "", indent=False)
    para(doc, "Documento estructurado según el protocolo de evaluación KAM: Diagnóstico "
              "Estratégico, Calidad de la Solución, Implementación Real e Impacto Cuantificable.",
         indent=False, align=WD_ALIGN_PARAGRAPH.CENTER, size=11, italic=True)
    page_break(doc)

    # ------------------------------------------------------ resumen ejecutivo
    heading(doc, "Resumen Ejecutivo", 1)
    para(doc, "La participación en anaquel (share of shelf) se medía contando caras de producto "
              "a mano en el punto de venta. El resultado de esa operación es un número sin "
              "artefacto: no puede recalcularse, no puede auditarse y no puede compararse con el "
              "mes anterior, porque el criterio de conteo cambia con la persona que cuenta.")
    para(doc, "El sistema desarrollado sustituye ese procedimiento por una fotografía. El "
              "analista toma una imagen de la góndola y, en menos de siete segundos, obtiene el "
              "conteo de caras, la participación por fabricante y la posición de cada producto "
              "detectado. La fotografía, las coordenadas de cada caja, la versión del modelo "
              "empleado y la marca temporal quedan persistidas, de modo que cualquier cifra puede "
              "reconstruirse posteriormente.")
    para(doc, "El aporte metodológico central no es el conteo automático, que constituye la parte "
              "previsible del problema, sino la decisión de que el sistema declare aquello que no "
              "puede determinar. Un tercio de las caras fotografiadas en góndola carece de marca "
              "legible a la resolución del recorte. El modelo inicial las repartía entre las marcas "
              "conocidas e inflaba a un competidor 2,7 veces mientras subrepresentaba al cliente 2,5 "
              "veces. Al incorporar una clase explícita de No identificado, el error total del "
              "reporte se redujo de 31,8 a 18,3 puntos porcentuales.")
    para(doc, "El proyecto se encuentra en fase de validación. Las etiquetas que sustentan las "
              "mediciones fueron generadas con asistencia de inteligencia artificial y no cuentan "
              "aún con confirmación humana; el instrumento para producirla está desplegado y "
              "operativo.")
    para(doc, "", indent=False, spacing=1.0)

    table(doc, 1, "Parámetros Generales del Caso",
          ["Concepto", "Dato"],
          [["Período de desarrollo", "28 de julio – 9 de septiembre de 2026 (44 días calendario)"],
           ["Jornadas con entregas registradas", "14"],
           ["Fotografías de góndola procesadas", "306"],
           ["Recortes de producto generados", "19.209"],
           ["Cajas con veredicto de producto", "3.142"],
           ["Cajas en el conjunto de entrenamiento", "58.965"],
           ["Clases reportadas", "Henkel, Afix, Sika, Otros, No identificado"],
           ["Latencia de análisis por fotografía", "5,2 – 6,8 segundos"],
           ["Equipo", "1 perfil full-stack"]],
          "Las jornadas y entregas provienen del historial de versiones del repositorio. La "
          "latencia corresponde a tres mediciones extremo a extremo sobre fotografías reales de "
          "campo, ejecutadas en una GPU NVIDIA RTX 4060 de 8 GB.",
          widths=[6.5, 9.5])
    page_break(doc)

    # -------------------------------------------------------------------- A
    heading(doc, "A. Diagnóstico Estratégico", 1)
    heading(doc, "A.1 El Problema en Términos de Negocio", 2)
    para(doc, "La categoría de adhesivos y selladores compite por espacio físico en la góndola "
              "del canal ferretero. La proporción de ese espacio que ocupa cada fabricante determina "
              "decisiones de negociación con el punto de venta, de reposición y de inversión en "
              "material de exhibición. Medir esa proporción exige contar cuántas caras de producto "
              "de cada marca resultan visibles en el anaquel.")
    para(doc, "El procedimiento vigente consistía en que una persona contara esas caras en el "
              "pasillo y registrara el total en un formulario. Dicho procedimiento produce un "
              "número, pero no produce evidencia. Una vez que el analista abandona el punto de "
              "venta, no existe manera de verificar el conteo, de recalcularlo bajo otro criterio "
              "ni de compararlo con el de la visita anterior en igualdad de condiciones.")

    heading(doc, "A.2 Causa Raíz", 2)
    para(doc, "El problema no residía en la velocidad del conteo sino en la ausencia de un "
              "artefacto verificable. Dos analistas que cuentan la misma góndola producen cifras "
              "distintas —difieren en si un producto acostado cuenta, en si cuenta el de la segunda "
              "fila, en si cuenta el que está a medio tapar— y ninguna de las dos cifras admite "
              "revisión posterior.")
    para(doc, "De esa ausencia se derivan tres consecuencias que el negocio sí percibía. En primer "
              "lugar, la serie histórica de un punto de venta mezcla criterios de personas "
              "distintas, de modo que una variación entre meses no puede atribuirse al anaquel o al "
              "analista. En segundo lugar, no existe manera de auditar una cifra atípica. En tercer "
              "lugar, cualquier tablero construido sobre esos conteos hereda su incertidumbre sin "
              "declararla.")

    heading(doc, "A.3 Por Qué No Era un Problema Superficial", 2)
    para(doc, "La solución aparente —automatizar el conteo con un modelo de detección— resuelve la "
              "velocidad y deja intacta la verificabilidad si el modelo opera como una caja negra "
              "que emite un número. Un detector automático que se equivoca de forma sistemática y "
              "silenciosa resulta más perjudicial que un conteo manual, porque su consistencia se "
              "confunde con exactitud.")
    para(doc, "Este riesgo se materializó durante el desarrollo y quedó documentado. El detector se "
              "entrena sobre sus propias detecciones previas (pseudo-etiquetado; Lee, 2013), "
              "mecanismo que permite aprovechar fotografías sin anotar pero que devuelve cada falso "
              "positivo al entrenamiento como ejemplo positivo. El modelo aprendía que una etiqueta "
              "de precio o una caja de cartón constituyen producto, y lo aprendía con creciente "
              "seguridad en cada ronda.")

    # -------------------------------------------------------------------- B
    heading(doc, "B. Calidad de la Solución", 1)
    heading(doc, "B.1 Principio de Diseño: Preferir la Abstención Declarada al Dato Inventado", 2)
    para(doc, "La decisión de arquitectura más relevante fue que el sistema declare explícitamente "
              "aquello que no puede determinar, en lugar de emitir la conjetura más probable. Un "
              "reporte que atribuye el 32 % de las caras a la categoría No identificado resulta más "
              "útil para negociar que uno que reparte ese 32 % entre las marcas, dado que el segundo "
              "no permite confiar en ninguna de sus cifras.")
    para(doc, "El principio se aplicó de manera consistente en cuatro puntos del sistema. El "
              "clasificador de marca dispone de una clase de abstención. El procedimiento de "
              "revisión descarta los empates en lugar de resolverlos arbitrariamente. La promoción "
              "de un modelo nuevo exige superar dos criterios independientes y se rechaza si no los "
              "cumple. El instrumento de etiquetado ofrece No se lee como respuesta de primera "
              "clase, distinta de Otros: la primera es una abstención que no entrena nada, la "
              "segunda es la afirmación positiva de que se lee una marca ajena a las reportadas.")

    heading(doc, "B.2 Solución Implementada", 2)
    para(doc, "El sistema se compone de cuatro elementos encadenados. Un detector de una sola clase "
              "localiza cada cara de producto en la fotografía. Un clasificador asigna a cada caja "
              "detectada uno de cinco valores de fabricante. Una aplicación web recibe la fotografía "
              "y devuelve el resultado anotado sobre la imagen. Una base de datos relacional "
              "persiste la fotografía, las coordenadas de cada detección, la participación "
              "calculada, el establecimiento, la marca temporal y la versión de los modelos "
              "empleados.")
    para(doc, "Este último elemento habilita la comparación histórica. Al registrarse la versión del "
              "modelo junto con cada medición, una variación en la participación entre dos fechas "
              "puede atribuirse al anaquel o al modelo, distinción imposible cuando la trazabilidad "
              "del modelo no se conserva. Sin ese registro, una actualización del modelo se leería "
              "como un movimiento de mercado.")

    heading(doc, "B.3 Creatividad Aplicada: Buscar el Error por Geometría, No por Confianza", 2)
    para(doc, "Corregir los falsos positivos exige encontrarlos, y revisar 16.068 recortes de forma "
              "indiscriminada resulta inviable para un equipo pequeño. La hipótesis natural —que el "
              "modelo resulta menos confiable allí donde se equivoca— se sometió a prueba y resultó "
              "falsa: sobre las 3.142 cajas evaluadas, la tasa de falsos positivos se mantiene entre "
              "4,7 % y 7,5 % en todas las bandas de confianza, sin tendencia alguna.")
    para(doc, "La forma de la caja, en cambio, sí discrimina. Los envases de la categoría son tubos "
              "y cartuchos que se exhiben de pie, de modo que una caja alta y angosta suele "
              "corresponder a un producto real, mientras que una caja ancha suele corresponder a un "
              "elemento del mobiliario, un cartel o un empaque colectivo.")
    para(doc, "", indent=False, spacing=1.0)

    table(doc, 2, "Tasa de Falsos Positivos Según la Relación Ancho/Alto de la Caja Detectada",
          ["Relación ancho/alto", "Cajas", "Falsos positivos", "Tasa"],
          [["Hasta 0,5 (envase de pie)", "2.575", "71", "2,8 %"],
           ["0,5 a 0,8", "310", "30", "9,7 %"],
           ["0,8 a 1,2 (aproximadamente cuadrada)", "99", "24", "24,2 %"],
           ["1,2 a 2,5", "147", "47", "32,0 %"],
           ["Superior a 2,5 (caja muy apaisada)", "11", "8", "72,7 %"]],
          "El ordenamiento de la cola de revisión por este criterio concentra aproximadamente la "
          "mitad de los falsos positivos pendientes en el 19 % del volumen de revisión, lo que "
          "reduce el esfuerzo estimado de once horas a dos horas y media de trabajo humano.",
          widths=[7.0, 2.4, 3.5, 2.5])

    heading(doc, "B.4 Alineación con la Estrategia de Tercerización", 2)
    para(doc, "La mejora del modelo se diseñó como una tarea ejecutable por personal no "
              "especializado. El instrumento de revisión desplegado presenta la caja detectada "
              "dibujada sobre su entorno de góndola —no el recorte aislado, que resulta indecidible "
              "incluso para una persona— y plantea dos preguntas de respuesta inmediata. Un equipo "
              "de cinco personas cubre la fase prioritaria en aproximadamente treinta minutos por "
              "persona.")
    para(doc, "El instrumento incorpora un mecanismo de control de calidad: uno de cada veinte "
              "recortes se asigna a los cinco revisores simultáneamente, y esos casos se presentan "
              "al comienzo de la cola. La comparación de las respuestas coincidentes permite "
              "detectar a un revisor cuyo criterio se desvía sistemáticamente antes de que su "
              "trabajo ingrese al entrenamiento, y no después de varias horas de esfuerzo "
              "posiblemente inutilizable.")

    # -------------------------------------------------------------------- C
    heading(doc, "C. Implementación Real", 1)
    heading(doc, "C.1 Recursos y Tiempo de Ejecución", 2)
    table(doc, 3, "Recursos Consumidos Durante el Desarrollo",
          ["Concepto", "Medición"],
          [["Período de ejecución", "28 de julio – 9 de septiembre de 2026 (44 días)"],
           ["Jornadas efectivas con entregas", "14 días"],
           ["Entregas versionadas (commits)", "32"],
           ["Volumen de código", "6.805 líneas (Python 5.464; TypeScript 996; SQL 345)"],
           ["Migraciones de base de datos", "3 versionadas y documentadas"],
           ["Rondas de entrenamiento del detector", "6 ejecutadas, 5 evaluadas, 1 rechazada"],
           ["Infraestructura de cómputo", "1 GPU NVIDIA RTX 4060 (8 GB), local"]],
          "Las cifras provienen del historial de versiones del repositorio, que constituye "
          "evidencia verificable. Las horas-hombre exactas deben completarse con el registro de "
          "tiempo del recurso asignado; no se estiman en este documento para no introducir un dato "
          "sin respaldo.",
          widths=[6.5, 9.5])

    heading(doc, "C.2 Costos Directos de Operación", 2)
    table(doc, 4, "Costos Directos Recurrentes",
          ["Concepto", "Costo", "Observación"],
          [["Alojamiento de aplicación (Vercel)", "Sin costo", "Plan actual del proyecto"],
           ["Base de datos y almacenamiento (Supabase)", "Sin costo", "Plan actual del proyecto"],
           ["Asistencia de desarrollo (Claude Code)", "≈ USD 20", "Plan actual del proyecto"],
           ["Cómputo de entrenamiento e inferencia", "Sin costo marginal", "Hardware local"]],
          "El diseño evita deliberadamente los servicios de inferencia por consumo. El costo "
          "marginal de analizar una fotografía adicional es nulo, lo que permite escalar el volumen "
          "de auditorías sin revisar el presupuesto.",
          widths=[7.0, 3.6, 4.8])

    heading(doc, "C.3 Qué Cambió en la Operación", 2)
    for t in [
        "Antes el conteo se realizaba en el pasillo y consumía el tiempo del analista frente a la "
        "góndola; hoy se toma una fotografía y el conteo se resuelve en menos de siete segundos.",
        "Antes la cifra no conservaba evidencia; hoy la fotografía y las coordenadas de cada caja "
        "quedan almacenadas y el conteo puede reconstruirse.",
        "Antes una cifra atípica no podía revisarse; hoy puede examinarse la imagen anotada y "
        "verificarse caja por caja.",
        "Antes toda cara contaba para alguna marca; hoy las caras cuya marca no es legible se "
        "reportan como tales y no se atribuyen a un fabricante.",
        "Antes una variación entre dos visitas mezclaba el cambio del anaquel con el cambio de "
        "criterio del analista; hoy el criterio es el mismo modelo, y la versión que produjo cada "
        "medición queda registrada.",
    ]:
        bullet(doc, t)

    heading(doc, "C.4 Qué Información Nueva Obtiene el Negocio", 2)
    para(doc, "La fotografía contiene más información que el conteo que se extraía de ella "
              "manualmente. Al conservarse las coordenadas de cada detección, la medición deja de "
              "ser un escalar y pasa a constituir una descripción del anaquel.")
    for t in [
        "Participación por fabricante sobre el total de caras detectadas, con la fracción no "
        "identificable declarada por separado.",
        "Posición de cada cara en la imagen, lo que permite analizar la distribución vertical del "
        "espacio: qué fabricante ocupa las alturas de mayor visibilidad.",
        "Densidad de exhibición por fotografía, mediante el conteo total de caras sobre una "
        "superficie comparable.",
        "Calidad de la captura, inferida de la proporción de caras no identificables, que "
        "constituye una señal directa sobre las condiciones de la fotografía.",
        "Serie histórica por establecimiento, dado que cada medición conserva el punto de venta, "
        "la marca temporal y la versión del modelo.",
    ]:
        bullet(doc, t)

    # -------------------------------------------------------------------- D
    heading(doc, "D. Impacto Cuantificable", 1)
    heading(doc, "D.1 Tiempo de Medición", 2)
    para(doc, "El análisis completo de una fotografía —detección, clasificación de marca, "
              "persistencia y retorno del resultado anotado— se resolvió en 5,2, 6,3 y 6,8 segundos "
              "en tres mediciones extremo a extremo sobre imágenes de campo. Una de esas fotografías "
              "contenía 290 caras de producto.")
    para(doc, "Nota metodológica. La comparación con el procedimiento manual requiere la línea base "
              "de tiempo del conteo en góndola, que debe provenir del registro de la operación. No "
              "se estima en este documento. La cifra que aquí se acredita es exclusivamente el "
              "tiempo de máquina, que resulta verificable y reproducible.", italic=True)

    heading(doc, "D.2 Calidad de la Detección", 2)
    table(doc, 5, "Comportamiento del Detector Frente al Conjunto de Referencia de 3.142 Cajas",
          ["Indicador", "Versión inicial", "Versión vigente", "Variación"],
          [["Falsos positivos que aún detecta", "161 de 180", "144 de 180", "−17 casos"],
           ["Productos reales que conserva", "2.909 (98,2 %)", "2.931 (99,0 %)", "+22 casos"],
           ["Precisión (mAP 50-95)", "—", "0,830", "—"]],
          "Ambas versiones se evaluaron en el punto de operación real de la aplicación. La "
          "comparación se realiza contra el conjunto de referencia y no contra la métrica mAP, dado "
          "que las etiquetas de validación son producidas por el modelo anterior y esa métrica "
          "premia parcialmente la coincidencia con el propio maestro.",
          widths=[5.6, 3.4, 3.4, 3.0])

    heading(doc, "D.3 Fidelidad del Reporte de Participación", 2)
    para(doc, "El indicador que califica a este sistema no es la exactitud por clase sino la "
              "distancia entre la participación reportada y la real. La incorporación de la clase de "
              "abstención se evaluó bajo ese criterio sobre 436 recortes de validación.")
    table(doc, 6, "Participación Reportada Frente a la Composición Real del Conjunto de Validación",
          ["Clase", "Real", "Sin abstención", "Con abstención"],
          [["Henkel", "23,6 %", "24,3 %", "16,1 %"],
           ["Sika", "9,9 %", "17,2 %", "8,3 %"],
           ["Afix", "14,7 %", "30,7 %", "20,0 %"],
           ["Otros", "20,0 %", "27,8 %", "23,9 %"],
           ["No identificado", "31,9 %", "0,0 %", "31,9 %"],
           ["**Error absoluto acumulado**", "**—**", "**31,8 pp**", "**18,3 pp**"]],
          "pp = puntos porcentuales. En la configuración sin abstención las cuatro marcas aparecen "
          "simultáneamente sobrerrepresentadas, lo que resulta aritméticamente necesario: el 31,9 % "
          "de caras no identificables debía atribuirse a alguna de ellas. La aparente exactitud de "
          "Henkel en esa configuración (24,3 % frente a 23,6 %) proviene de la compensación entre "
          "dos errores de signo contrario y no de una medición correcta.",
          widths=[5.6, 3.4, 3.4, 3.6])

    heading(doc, "D.4 Trazabilidad y Comparación Histórica", 2)
    para(doc, "Cada análisis persiste el establecimiento, la marca temporal, la fotografía "
              "original, las coordenadas y la confianza de cada detección, la participación "
              "calculada y el identificador de las versiones de detector y clasificador empleadas. "
              "Esta última pieza distingue una serie histórica interpretable de una acumulación de "
              "cifras: permite establecer si la variación observada entre dos visitas corresponde a "
              "un cambio en el anaquel o a un cambio en el instrumento de medición.")

    # --------------------------------------------------------- limitaciones
    heading(doc, "Limitaciones y Trabajo Pendiente", 1)
    para(doc, "Se declaran de forma explícita, en aplicación del principio expuesto en el apartado "
              "B.1.")
    for t in [
        "Las etiquetas de referencia no cuentan con confirmación humana. Las 3.142 cajas y las "
        "2.962 etiquetas de marca que sustentan las mediciones fueron generadas con asistencia de "
        "inteligencia artificial mediante inspección visual de los recortes. Constituyen una "
        "referencia razonable, no una verdad de campo. El instrumento para producir la confirmación "
        "está desplegado y operativo.",
        "Henkel se subreporta en la configuración vigente (16,1 % frente a 23,6 % real). El "
        "clasificador asigna a la clase de abstención caras Henkel que sí resultaban legibles. La "
        "corrección requiere ampliar los ejemplos etiquetados de esa marca.",
        "El 80 % de los falsos positivos identificados persiste. Los 180 casos corregidos "
        "representan el 0,36 % de las 58.965 cajas de entrenamiento, proporción insuficiente para "
        "desplazar el comportamiento del modelo.",
        "El aporte de fotografías adicionales sin etiqueta humana está agotado. Una ronda de "
        "entrenamiento que incorporó 36 fotografías nuevas de un establecimiento y una fecha "
        "distintos no mejoró ningún indicador y fue rechazada. El avance depende de la revisión "
        "humana y no del volumen fotográfico.",
        "No se dispone de línea base del procedimiento manual, sin la cual el ahorro de tiempo no "
        "puede acreditarse como cifra.",
    ]:
        bullet(doc, t, numbered=True)

    # ---------------------------------------------------------------- anexo
    heading(doc, "Anexo. Evidencia Técnica Disponible", 1)
    for t in [
        "Repositorio con 32 entregas versionadas, que documenta la totalidad del período de "
        "desarrollo.",
        "Informe de evaluación y rechazo de la ronda 6, con las métricas que fundamentan la "
        "decisión.",
        "Registro de las 3.142 cajas evaluadas, con coordenadas recuperadas por correlación de "
        "plantilla sobre la fotografía original.",
        "Matriz de confusión y curva de entrenamiento del clasificador de marca.",
        "Procedimiento reproducible de reentrenamiento, parametrizado y ejecutable en un solo "
        "comando.",
        "Instrumento de revisión desplegado, con cola de 3.072 recortes ordenada por rendimiento "
        "esperado.",
    ]:
        bullet(doc, t)

    # ----------------------------------------------------------- referencias
    page_break(doc)
    heading(doc, "Referencias", 1)
    reference(doc, "Lee, D.-H. (2013). Pseudo-label: The simple and efficient semi-supervised "
                   "learning method for deep neural networks. ICML Workshop on Challenges in "
                   "Representation Learning.")
    reference(doc, "Liu, Z., Mao, H., Wu, C.-Y., Feichtenhofer, C., Darrell, T., & Xie, S. (2022). "
                   "A ConvNet for the 2020s. Proceedings of the IEEE/CVF Conference on Computer "
                   "Vision and Pattern Recognition, 11976–11986.")
    reference(doc, "Ultralytics. (2024). YOLO11 [Software de cómputo]. "
                   "https://github.com/ultralytics/ultralytics")

    return doc


if __name__ == "__main__":
    save_verified(build(), OUT)
