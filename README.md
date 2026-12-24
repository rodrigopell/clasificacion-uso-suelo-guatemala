# Clasificación de uso del suelo en la Ciudad de Guatemala con Sentinel-2 y deep learning

Clasificación a 10 m del uso y la cobertura del suelo del área metropolitana de la Ciudad de Guatemala con una red
**U-Net** entrenada sobre imágenes **Sentinel-2 L2A** y etiquetas **ESA WorldCover 2021**. El mapa resultante se
usa para caracterizar el entorno de las estaciones de PM2.5 del MARN (porcentaje urbano y de vegetación) como
variable del proyecto [calidad-aire-pm25-guatemala](https://github.com/rodrigopell/calidad-aire-pm25-guatemala).

**Autor:** Rodrigo Pellecer, Ingeniero Ambiental (Universidad Anáhuac Cancún).

![Mapa de uso del suelo con U-Net comparado con WorldCover](outputs/figuras/06_mapa_final_comparacion.png)

## Objetivos

1. Entrenar y evaluar un modelo de segmentación semántica (U-Net con codificador ResNet-34 preentrenado) con datos
   abiertos y acceso por STAC, en Google Colab con GPU T4.
2. Compararlo con un Random Forest por píxel (el enfoque del curso CopernicusLAC 2026 en SNAP) y con WorldCover.
3. Calcular el porcentaje urbano y de vegetación en radios de 500, 1000 y 2000 m alrededor de las estaciones de PM2.5
   LAM, I21, UM2, UMV y URL.

## Área de estudio

Rectángulo de 28 x 32 km (lon −90.68 a −90.42, lat 14.43 a 14.72) que cubre Guatemala, Mixco, Villa Nueva, parte de
San Miguel Petapa y el norte del lago de Amatitlán. Archivo: `data/aoi_ciudad_guatemala.geojson`. Proyección de trabajo:
UTM zona 15 N (EPSG:32615).

## Datos

| Dato | Producto | Acceso |
|---|---|---|
| Imágenes | Sentinel-2 L2A, 10 bandas (B02–B08, B8A, B11, B12) y capa SCL | STAC de Microsoft Planetary Computer (respaldo: Earth Search de Element 84) |
| Etiquetas | ESA WorldCover 10 m 2021 v200, tesela N12W093 | STAC de Microsoft Planetary Computer (respaldo: COG público de ESA) |
| Estaciones | Coordenadas aproximadas de los boletines del MARN | `data/estaciones.csv` |

### ¿Por qué 2021?

WorldCover v200 representa 2021 y es la versión más reciente publicada. Usar imágenes del mismo año evita que
cambios reales en el terreno entre la fecha de la imagen y la de la etiqueta (nuevas lotificaciones, pérdida de
bosque) se conviertan en errores de entrenamiento.

### Escenas Sentinel-2 (verificadas por STAC el 22 de diciembre de 2026)

Compuesto de mediana de 4 fechas de la época seca de 2021. Cada fecha usa dos productos de la misma órbita relativa
(R040): la tesela **15PYS** cubre la ciudad y la **15PYR** el extremo sur. El porcentaje de nubes es el de la tesela
completa según los metadatos; el notebook elimina nubes y sombras residuales con la capa SCL.

| Fecha | Tesela | Identificador | Nubes % |
|---|---|---|---|
| 2021-01-29 | 15PYS | `S2B_MSIL2A_20210129T162529_R040_T15PYS_20210130T092314` | 0.38 |
| 2021-01-29 | 15PYR | `S2B_MSIL2A_20210129T162529_R040_T15PYR_20210130T093416` | 0.65 |
| 2021-02-03 | 15PYS | `S2A_MSIL2A_20210203T162501_R040_T15PYS_20210204T044540` | 1.24 |
| 2021-02-03 | 15PYR | `S2A_MSIL2A_20210203T162501_R040_T15PYR_20210204T044615` | 0.05 |
| 2021-03-05 | 15PYS | `S2A_MSIL2A_20210305T162141_R040_T15PYS_20210306T171519` | 0.10 |
| 2021-03-05 | 15PYR | `S2A_MSIL2A_20210305T162141_R040_T15PYR_20210306T161025` | 0.30 |
| 2021-12-10 | 15PYS | `S2A_MSIL2A_20211210T162701_R040_T15PYS_20211210T230900` | 1.88 |
| 2021-12-10 | 15PYR | `S2A_MSIL2A_20211210T162701_R040_T15PYR_20211211T001957` | 0.19 |

Hay 4 fechas de respaldo (8 productos) en `data/escenas_sentinel2.csv` y en el notebook (`USAR_RESPALDO = True`).
Todas las escenas tienen versión de procesamiento 02.12 o 03.00, así que no llevan el desplazamiento de −1000 en
reflectancia que ESA introdujo en enero de 2022; el notebook lo comprueba antes de usarlas.

**No hace falta descargar los productos completos:** el notebook lee por STAC solo la ventana del área de estudio
en lugar de los productos completos y guarda el compuesto en Google Drive. Si quieres abrir las escenas en SNAP, búscalas en el
Copernicus Browser por tesela y fecha; allí el nombre puede mostrar otra versión de procesamiento (por ejemplo N0500,
la colección reprocesada) y otra fecha de generación.

### Clases

WorldCover se agrupa en 6 clases:

| Clase | Códigos WorldCover |
|---|---|
| Árboles | 10 |
| Arbustos y pastizal | 20, 30 |
| Cultivos | 40 |
| Urbano | 50 |
| Suelo desnudo | 60 |
| Agua y humedal | 80, 90, 95 |

## Método

1. **Compuesto:** carga de las bandas a 10 m (las de 20 m con interpolación bilineal), máscara de nubes, sombras y
   píxeles sin datos con SCL, y mediana por píxel.
2. **Etiquetas:** WorldCover reproyectado a la misma grilla con vecino más cercano.
3. **División espacial:** bloques de 5.12 km asignados a entrenamiento (70 %), validación (15 %) y prueba (15 %),
   eligiendo la asignación con la distribución de clases más parecida entre divisiones. Esto evita que parches vecinos
   inflen las métricas.
4. **Modelo de referencia:** Random Forest (200 árboles) con las 10 bandas, NDVI y NDBI.
5. **U-Net:** codificador ResNet-34 preentrenado en ImageNet adaptado a 10 bandas, parches de 256 x 256, aumentos por
   rotación y reflejo, pérdida de entropía cruzada ponderada + Dice, precisión mixta y detención temprana por mIoU de
   validación. Los puntos de control se guardan en Drive para continuar si Colab se reinicia.
6. **Evaluación:** exactitud global, kappa, IoU, precisión, sensibilidad y F1 por clase en los bloques de prueba,
   matriz de confusión, mapa completo con ventanas traslapadas y comparación de áreas con WorldCover.
7. **Estaciones:** porcentaje de cada clase, NDVI medio y porcentaje de píxeles con NDVI > 0.4 dentro de círculos de
   500, 1000 y 2000 m.

## Estructura del repositorio

```
clasificacion-uso-suelo-guatemala/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── 01_clasificacion_uso_suelo_guatemala.ipynb   # todo el flujo, listo para Colab
├── data/
│   ├── escenas_sentinel2.csv        # 16 productos (8 principales y 8 de respaldo)
│   ├── worldcover_teselas.csv       # tesela N12W093, 2021 v200
│   ├── estaciones.csv               # coordenadas APROXIMADAS de las estaciones del MARN
│   └── aoi_ciudad_guatemala.geojson
├── scripts/
│   └── verificar_escenas.py         # comprueba por STAC que las escenas existen
└── outputs/
    ├── figuras/                     # PNG generados por el notebook
    └── tablas/                      # métricas y cobertura por estación (CSV)
```

Los archivos pesados (compuesto, etiquetas, mapa final en GeoTIFF y modelos) se guardan en Google Drive, en
`MyDrive/clasificacion-uso-suelo-guatemala/`, y no se suben al repositorio.

## Cómo ejecutarlo

1. Abre `notebooks/01_clasificacion_uso_suelo_guatemala.ipynb` en Google Colab (desde GitHub: *Archivo → Abrir
   notebook → GitHub*).
2. *Entorno de ejecución → Cambiar tipo de entorno de ejecución → T4 GPU*.
3. Ejecuta todas las celdas. La primera vez autoriza el acceso a Google Drive.
4. Si la sesión se reinicia, vuelve a ejecutar todo: cada paso reutiliza lo que ya está en Drive y el entrenamiento
   continúa desde la última época guardada.
5. Al final, la sección 10 descarga un zip con figuras y tablas; cópialas a `outputs/` y súbelas al repositorio.

Para verificar las escenas en tu PC (Windows):

```
python -m pip install pystac-client planetary-computer pandas
python scripts/verificar_escenas.py
```

## Resultados

Corrida del 22 de diciembre de 2026 en Google Colab con GPU T4: 25 épocas de entrenamiento, unos 9 s por época.
Métricas sobre los bloques de prueba (1,048,000 píxeles), con WorldCover 2021 como referencia.

| Modelo | Exactitud global | mIoU | Kappa |
|---|---|---|---|
| U-Net ResNet-34 | 0.878 | 0.524 | 0.797 |
| Random Forest | 0.870 | 0.450 | 0.777 |

### IoU por clase

| Clase | U-Net | Random Forest | Píxeles de referencia |
|---|---|---|---|
| Árboles | 0.860 | 0.858 | 566,058 |
| Arbustos y pastizal | 0.438 | 0.386 | 74,400 |
| Cultivos | 0.361 | 0.239 | 48,134 |
| Urbano | 0.858 | 0.839 | 352,714 |
| Suelo desnudo | 0.379 | 0.231 | 6,573 |
| Agua y humedal | 0.248 | 0.146 | 121 |

La U-Net supera al Random Forest en todas las clases. Árboles y urbano se clasifican bien. Arbustos y pastizal,
cultivos y suelo desnudo se confunden entre sí. El IoU de agua no es representativo: los bloques de prueba solo
tienen 121 píxeles de esa clase.

![Matriz de confusión e IoU por clase](outputs/figuras/05_matriz_confusion_iou.png)

### Área por clase (km²)

| Clase | WorldCover | U-Net | Diferencia |
|---|---|---|---|
| Árboles | 508.53 | 493.20 | -15.33 |
| Arbustos y pastizal | 102.47 | 107.37 | 4.90 |
| Cultivos | 41.65 | 44.76 | 3.11 |
| Urbano | 247.21 | 252.31 | 5.10 |
| Suelo desnudo | 6.08 | 7.95 | 1.87 |
| Agua y humedal | 13.84 | 14.20 | 0.36 |

### Cobertura alrededor de las estaciones de PM2.5 (radio de 1000 m, U-Net)

| Estación | % urbano | % vegetación |
|---|---|---|
| UM2, Universidad Mariano Gálvez zona 2 | 97.3 | 2.7 |
| LAM, Laboratorio de Calidad del Agua | 68.6 | 31.4 |
| I21, INTECAP zona 21 | 53.2 | 44.7 |
| URL, Universidad Rafael Landívar zona 16 | 51.7 | 47.2 |
| UMV, Universidad Mariano Gálvez Villa Nueva | 23.0 | 73.0 |

Los radios de 500 y 2000 m y la comparación con WorldCover están en `outputs/tablas/cobertura_estaciones_pm25.csv`.
Las coordenadas de las estaciones son aproximadas (ver Limitaciones).

![Estaciones de PM2.5 con radios de 500, 1000 y 2000 m](outputs/figuras/07_estaciones_radios.png)

Tablas en `outputs/tablas/`: `metricas_unet_prueba.csv`, `metricas_rf_prueba.csv`, `resumen_modelos_prueba.csv`,
`area_por_clase.csv`, `cobertura_estaciones_pm25.csv`, `historial_entrenamiento.csv` y `escenas_usadas.csv`.

## Limitaciones

- **La referencia es WorldCover, no verificación en campo.** WorldCover tiene errores propios, así que las métricas
  miden el acuerdo con WorldCover. Un paso siguiente es validar con puntos interpretados en imágenes de alta
  resolución.
- **Coordenadas de estaciones aproximadas.** Se leyeron del mapa de los boletines del MARN y se actualizarán cuando el
  MARN confirme las exactas. El radio de 500 m es el más sensible a ese error.
- Con 5 estaciones, la relación entre cobertura del suelo y PM2.5 solo puede analizarse de forma descriptiva.
- El compuesto representa la época seca de 2021; la cobertura vegetal en época lluviosa es mayor.

## Fuentes y citas

- Contiene datos modificados de Copernicus Sentinel (2021), procesados por ESA.
- Zanaga, D., Van De Kerchove, R., Daems, D., et al. (2022). *ESA WorldCover 10 m 2021 v200*. Zenodo.
  https://doi.org/10.5281/zenodo.7254221
- Microsoft Planetary Computer: https://planetarycomputer.microsoft.com
- Iakubovskii, P. *Segmentation Models PyTorch*. https://github.com/qubvel-org/segmentation_models.pytorch
- Ronneberger, O., Fischer, P., Brox, T. (2015). U-Net: Convolutional Networks for Biomedical Image Segmentation.
  MICCAI 2015.
