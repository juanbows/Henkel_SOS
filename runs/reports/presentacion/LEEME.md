# Fotos para la presentación

Elegidas el 2026-11-20 entre 366 fotos que el modelo **nunca vio al entrenar**: fotos
de validación y del periodo de prueba, a resolución completa, nítidas y con buena luz.
Cada una pasó por la API tal cual, con la limpieza de duplicados, y la revisó un
evaluador visual independiente: Claude, en un proceso aparte. Cómo se eligieron, y la
evidencia de cada ronda (`seleccion/`), en `docs/presentacion.md`.

## 1. Góndola completa (la principal)

| | |
|---|---|
| Subir | `1_subir_gondola_completa.jpg` (4080×2296) |
| Resultado | `1_resultado_gondola_completa.jpg` (3840 px, para diapositiva) |
| Origen | Galaxy A07, 28 de octubre de 2026 (`photo_002147`) |
| Caras | 190 |
| Henkel | **33,7 %** |
| Topex | 22,6 % |
| Afix | 21,6 % |
| Sika | 10,0 % |
| Otros | 4,2 % |
| No identificado | 7,9 % |

La revisión visual le dio la mejor nota de todas las candidatas: «la foto es buena para
explicar el modelo… en las repisas 2 y 3 los colores coinciden con las marcas de forma
muy clara». Lo que se le puede objetar, por si alguien pregunta:
- en la repisa 4, a la derecha, algunos tubos Topex y Sista legibles quedaron en celeste
  («No identificado»);
- arriba hay unos blísteres con color dudoso.

## 2. Acercamiento (para explicar el detalle)

| | |
|---|---|
| Subir | `2_subir_acercamiento.jpg`: recorte de dos estantes de `photo_001305` (iPhone 16, 25 de septiembre) |
| Resultado | `2_resultado_acercamiento.jpg` |
| Caras | 48 |
| Afix | 31,2 % |
| Topex | 27,1 % |
| Henkel | 20,8 % |
| Sika | 16,7 % |
| Otros | 2,1 % |
| No identificado | 2,1 % |

Es la más nítida (9 de 10), y las cuatro marcas se leen. Sirve para mostrar de cerca
que cada producto lleva el color de su marca. Tiene unas pocas cajas de más sobre los
Sista: el revisor contó unos 36 envases de frente.

## Qué números decir

Los de la **góndola** son de esa foto. Los del **sistema** salen del test ciego, 8 fotos
que nunca se usaron para entrenar ni ajustar nada:
- error del share por marca de **1,8 puntos** por foto (el sistema anterior: 8,6);
- error del share de Henkel de **2,6 puntos** (antes: 14,1);
- marca correcta en el **89 %** de los productos (antes: 64 %);
- **93 %** de los productos de la góndola encontrados (antes: 77 %).

Conviene decir «caras detectadas» y no prometer el número exacto: entre corridas puede
moverse una unidad.

## En vivo

Con la API y la aplicación levantadas (`docs/demo-calle80.md`), subir el archivo
`1_subir_...` o `2_subir_...` **tal cual**. Sale lo mismo que en el `resultado`
correspondiente. No hay que reguardar ni editar el archivo, porque cambiar los bytes
cambia el resultado.
