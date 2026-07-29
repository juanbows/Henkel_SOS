# Annotation policy (Henkel SOS facings)

## Classes

- `product_facing`: unidad o empaque frontal identificable.
- `tray_or_box`: bandeja/exhibidor que agrupa productos y puede taparlos parcialmente.
- `promo_occluder`: material promocional (p.ej. stickers amarillos) que tapa el producto.
- `empty_slot`: espacio potencialmente vacio (agotado) — solo si se decide anotar agotados.
- `shelf_edge`: separador de nivel de estante — opcional.

## Reglas

1. Anotar cada facing visible con bounding box ajustada al contorno visible.
2. Si una promocion tapa parcialmente el producto pero el frente aun se identifica,
   anotar como `product_facing` (registrar `occluded=true` como atributo en CVAT).
3. Si una bandeja/caja expositora tapa productos individuales no identificables,
   anotar la bandeja completa como `tray_or_box`, no los productos internos.
4. Si el material promocional impide determinar el SKU, anotar como `promo_occluder`,
   no como `product_facing`.
5. No mezclar cajas de precio, codigos de barra ni pictogramas de seguridad con `product_facing`.
6. Productos fuera de catalogo: igual anotar como `product_facing` (el detector es
   agnostico a SKU); el `sku_id` "unknown" se resuelve en la etapa de reconocimiento.
7. `empty_slot` y `shelf_edge` son opcionales — no anotar salvo instruccion explicita del proyecto.
8. Evitar rotaciones excesivas al anotar: la gondola es mayormente horizontal/vertical.

## Casos ambiguos

Si aparece un caso no cubierto aca, documentarlo en este archivo antes de decidir
un criterio individual.
