# Bitácora de la ronda 8 (2026-11-06 a 2026-11-20)

Qué se hizo, en orden, con las decisiones y los errores. El detalle técnico está en
[ronda8.md](ronda8.md). La elección de las fotos para la presentación, en
[presentacion.md](presentacion.md).

## 2026-11-06: fotos, medida honesta, clasificador

**El pedido.** Usar las fotos de campo del grupo de WhatsApp para mejorar el modelo,
sin los chats, con criterio técnico, y apoyarse en Claude para analizar imágenes en
lotes chicos. Se aclaró que el apoyo de Claude sería **con la suscripción de Claude
Code**, no con una clave de API.

**El zip de 7,4 GB tenía el índice roto.** Mostraba 1.427 de 2.270 entradas y parecía
terminar el 8 de octubre. Recorriendo las cabeceras locales salieron todas, hasta el
6 de noviembre. El segundo zip, «FOTOS DESDE EL 8 OCTUBRE», resultó ser casi entero una
copia del primero: aportó 3 fotos nuevas.

**Selección.** Se descartaron casi duplicados por dHash y se armaron splits por día, con
un test temporal desde el 2026-10-20.

**Test ciego.** Se eligieron 8 fotos de ese periodo y se etiquetaron a ciegas sus 1.762
cajas. Contra ese test, el sistema activo acertaba la marca en el **64,2 %** de los
productos, no en el 85,6 % que decían los documentos.

**Clasificador.** Se probaron tres versiones:
- **v0:** solo una receta nueva (afinar `stages.3`, letterbox), 84,8 %;
- **v1:** más 1.250 etiquetas nuevas, 86,7 %;
- **v2:** más 3.024 minadas y 194 reetiquetas, 89,3 %.

**«No producto».** Se probó el filtro «No producto» como reemplazo de las reglas
geométricas de descarte, con el umbral elegido en el dev.

**Supabase.** El proyecto estaba pausado y el usuario lo reactivó.

## 2026-11-06 al 11: detector y etiquetado con la suscripción

**Dataset del detector.** 1.923 fotos, con las pseudo-etiquetas de `round5_clean`
limpiadas caja por caja con v2.

**Entrenamiento.** Corrida `round8` de 60 épocas. La máquina tuvo varios problemas:
- **Caídas por memoria.** Se resolvieron con un trabajo pesado a la vez, con límite de
  memoria (`scripts/r8_job.sh`), y con `plots: false`.
- **WSL se apagaba al cerrar VS Code.** Se resolvió con un `wsl.exe` oculto que lo
  mantiene vivo.
- **La GPU se compartía con juegos.** Se agregó `scripts/r8_gpu_guard.sh`, que pausa
  el entrenamiento cuando hay un juego abierto.

**Etiquetado con la suscripción.** Un proceso `claude -p` por hoja de 12 recortes,
porque el etiquetado dentro de la sesión interactiva había llevado la conversación a
83 MB y tumbaba el editor. Se validó contra el dev: 83 % de acuerdo en total y 97 % en
certeza alta. Un error del detector de límite de uso hizo fallar 193 hojas en segundos;
se corrigió.

**El 11 llegó el tercer zip** («fotos 6nov en adelante», 147 fotos). Lo cargó
`scripts/r8_ingest_zip.sh`: las fotos del 7 de noviembre en adelante van a train.
Al final quedaron 5.193 recortes etiquetados por la suscripción.

**El detector se pausó en la época 31 de 60** a pedido del usuario. Las épocas se
habían vuelto lentas, porque la memoria de video se desbordaba a la RAM, y el avance
por época era chico.

## 2026-11-20: promoción, limpieza, corrección

**El usuario decidió quedarse con lo medido.**
- Se detuvo el clasificador v3, que iba a medias, y el afinado corto del detector.
  Los dos quedaron listos para correr.
- Se promovieron `round8_e30` (la época 30) y `brand_r8_v2`.

**Limpieza del repositorio.**
- Se eliminó el código sin uso: la capa de SKU con FAISS, funciones vacías y
  configuraciones viejas.
- Las fotos de la raíz pasaron a `data/raw/campo/`.
- Los documentos viejos pasaron a `docs/historico/`.
- Se publicó a `main`.

**La búsqueda de una foto para la presentación destapó un error.** El detector nuevo
dejaba un tercio de sus cajas como duplicados del mismo producto: tapa, mitad, tubo. La
evaluación por caja los contaba como aciertos. Lo que se había reportado y publicado
estaba inflado:
- **share:** 1,78 puntos;
- **recall:** 94 % contra 72 %;
- **demo de la calle 80:** 314 caras.

**Corrección.**
- **API:** `drop_duplicates` deja una caja por producto.
- **Evaluación:** `evaluate_blind_products` cuenta productos físicos.
- **Documentos:** se corrigieron.

Con la medida corregida, el sistema viejo da **8,58 puntos** de error de share y el
activo, con la limpieza en su versión final, **1,80**. La demo de la calle 80 da 148
caras.

**Fotos para la presentación.** La principal es la góndola completa `photo_002147` y el
acercamiento es un recorte de `photo_001305`. Las dos se eligieron entre 366 fotos que
el modelo no vio, con revisión visual de Claude por la suscripción.

## Estado al cierre

- **API.** `round8_e30` + `brand_r8_v2` + filtro «No producto» + limpieza de
  duplicados.
- **Métricas.** Error de share 1,80 puntos (IC95 1,53-2,08), Henkel 2,55, marca 89,3 %
  y 93,1 % de los productos encontrados, en el test ciego, por producto físico.
- **Sin desplegar.** El tiempo por foto en CPU con estos modelos no está medido.
- **Listo para correr:**
  - clasificador v3 (`configs/recognition_r8_v3.yaml`);
  - afinado corto del detector (`configs/detection_r8_ft.yaml`);
  - limpiar los duplicados en las pseudo-etiquetas antes de reentrenar;
  - escala de entrada según el tamaño de la foto (`docs/presentacion.md`).
- **En esta máquina y no en git:**
  - los zips (11 GB) y las fotos normalizadas (8 GB): cómo regenerarlas está en
    [continuar-en-otra-maquina.md](continuar-en-otra-maquina.md);
  - la copia del primer frontend, en `/home/respaldos-henkel-sos/`.
