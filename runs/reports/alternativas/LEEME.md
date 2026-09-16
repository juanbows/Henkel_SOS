# Alternativas de la calle 80

Las siete fotografías del punto de venta, procesadas con el modelo activo y **sin
encuadre**. Existen para dos cosas: probar la aplicación desde otra máquina, y
tener respuesta si en el evento alguien pide ver una góndola distinta.

## Qué devuelve cada una

| Foto | Caras | Henkel | Afix | Topex | Sika | Otros | No ident. |
|---|---|---|---|---|---|---|---|
| photo_000307 | 248 | 16,9 % | 12,1 % | 15,7 % | 25,4 % | 8,1 % | 21,8 % |
| photo_000308 | 230 | 17,8 % | 12,2 % | 15,7 % | 24,3 % | 10,0 % | 20,0 % |
| photo_000309 | 233 | 14,6 % | 8,2 % | 16,3 % | 22,7 % | 12,0 % | 26,2 % |
| photo_000310 | 254 | 16,5 % | 11,8 % | 16,6 % | 18,5 % | 11,4 % | 25,2 % |
| **photo_000311** | 234 | **25,6 %** | 18,8 % | 15,0 % | 12,8 % | 7,3 % | 20,5 % |
| photo_000312 | 231 | 15,6 % | 11,7 % | 16,0 % | 22,9 % | 8,7 % | 25,1 % |
| **photo_000313** | 222 | 23,5 % | 22,5 % | 18,0 % | 11,7 % | 9,9 % | **14,4 %** |

Los `.jpg` de esta carpeta son esas salidas. `referencia.csv` tiene la misma tabla.

## Cómo leerlas

**photo_000313 es la de la presentación**, pero acá aparece con 222 caras y no
con las 158 del entregable: la versión de la demostración va recortada a los tres
estantes centrales, donde esta fotografía está limpia. El recorte deja fuera el
estante superior, con su cartón de exhibición, y el inferior, con los tapones de
la fila de atrás. Por eso su fracción no identificada baja de 14,4 % a 7,6 %.

**photo_000311 es la segunda opción**, con la participación de Henkel más alta de
las siete.

**Las cuatro restantes salen peor**, y el motivo es el mismo en todas: tienen más
cartelería de marca y más bandejas con ficha impresa al frente, que el detector
marca como producto y el clasificador cuenta como una cara de la marca impresa en
ellas. Se nota en la fracción no identificada, que trepa por encima del 25 %.

## Para probar desde otra máquina

Las fotografías originales están en `fotos80/`. Se pueden subir tal cual a la
aplicación: no hace falta normalizarlas ni recortarlas, aunque el resultado va a
ser el de esta tabla y no el del entregable.

Para reproducir exactamente la imagen de la presentación hay que usar
`runs/reports/GONDOLA_CALLE80.jpg`, que ya viene recortada.
