# Proyecto Final: Introducción a Deep Learning

Ana Gabriela López Ortiz  
18002988  
PPDS - IA Machine Learning 

## Descripción
Este proyecto implementa tres arquitecturas de redes neuronales profundas con PyTorch, todas con un hilo conductor de compras.

| Modelo | Tarea | Notebook |
|---|---|---|
| MLP | Predecir el precio de productos de skincare (regresión) | `notebooks/01_MLP.ipynb` |
| CNN | Clasificar imágenes de prendas de vestir en 10 categorías | `notebooks/02_CNN.ipynb` |
| RNN | Predecir si una reseña recomienda el producto |  |

## Estructura del repositorio
```
├── README.md
├── data/
│   └── product_info.csv
└── notebooks/
    ├── 01_MLP.ipynb
    └── 02_CNN.ipynb
```

## Datasets

### 1. Sephora Products and Skincare Reviews (MLP)
- **Fuente:** Kaggle, de Nady Inky. Los datos fueron recolectados de la tienda en línea de Sephora en marzo de 2023.
- **Archivo usado:** `product_info.csv`, con 8494 productos y 27 columnas. Se filtró la categoría Skincare (2420 productos).
- **Variable objetivo:** `log(1 + precio)`, porque el precio tiene una distribución muy sesgada.

### 2. Clothing Dataset Small (CNN)
- **Fuente:** Repositorio `clothing-dataset-small` de Alexey Grigorev en GitHub (licencia CC0, dominio público): https://github.com/alexeygrigorev/clothing-dataset-small
- **Contenido:** 3781 imágenes de prendas de vestir en 10 clases: `dress`, `hat`, `longsleeve`, `outwear`, `pants`, `shirt`, `shoes`, `shorts`, `skirt` y `t-shirt`.
- **Desbalance:** La clase más grande (`t-shirt`) tiene bastantes más imágenes que la más pequeña (`skirt`), por lo que se usó una pérdida ponderada por clase.
- **Preparación:** Se unieron las particiones originales y se volvieron a dividir de forma estratificada: 70 % train (2646 imágenes), 15 % validation (567) y 15 % test (568). Se verificó que no hubiera imágenes duplicadas entre particiones.
- **Obtención de los datos:** El notebook clona el repositorio automáticamente, por lo que las imágenes no se incluyen en este repositorio.

### 3. Reseñas de Sephora (RNN)


## Modelos

### MLP
- **Variables de entrada:** tamaño, número de "me encanta", calificación, número de reseñas, características destacadas, número de ingredientes, banderas del producto, marca y categorías (144 columnas tras el preprocesamiento).
- **Preprocesamiento:** relleno con mediana, logaritmo en las variables sesgadas, estandarización y *one-hot encoding*. Todo se ajusta solo con el conjunto de entrenamiento.
- **División:** 70 % train, 15 % validation y 15 % test.
- **Arquitectura elegida:** capas ocultas de 256 y 128 neuronas con ReLU, dropout de 0.3 y una neurona de salida.
- **Entrenamiento:** Adam (learning rate 0.001, weight decay 0.0001), batch size de 64 y 100 épocas, guardando el mejor checkpoint según la loss de validación.
- **Experimentos:** se compararon seis configuraciones, variando arquitectura, dropout, weight decay y learning rate.

### CNN
- **Preprocesamiento:** imágenes redimensionadas a 128x128 y normalizadas. En entrenamiento se aplicó aumento de datos (volteo horizontal, rotación de hasta 15 grados y variación de brillo, contraste y saturación).
- **Modelo baseline:** red con cuatro bloques Convolución-BatchNorm-ReLU-MaxPooling y promedio global (391,946 parámetros). Mostró subajuste (cerca de 53 % de exactitud en validación).
- **Modelo final:** estructura vista en clase con cuatro bloques Convolución (3x3) → ReLU → MaxPooling (32, 64, 128 y 128 filtros), seguidos de Flatten, capa densa de 256 neuronas con ReLU, Dropout 0.5 y capa de salida de 10 neuronas (2,340,810 parámetros).
- **Entrenamiento:** Adam (learning rate 0.001, weight decay 0.0001), pérdida de entropía cruzada ponderada por clase, batch size de 32 y 40 épocas, guardando el mejor checkpoint según la pérdida de validación (época 25).
- **Evaluación:** exactitud, precisión, recall y F1 por clase, matriz de confusión y ejemplos de predicciones correctas e incorrectas.

## Resultados

### MLP (conjunto de test)
| Modelo | MAE (USD) | RMSE (USD) | R² |
|---|---|---|---|
| Mediana | 33.63 | 108.63 | -0.001 |
| Ridge | 21.31 | 97.61 | 0.653 |
| MLP | 21.27 | 94.08 | 0.667 |

### CNN
| Modelo | Exactitud en validación | Exactitud en test | F1 macro (test) |
|---|---|---|---|
| CNN baseline | 0.534 | No evaluado | No evaluado |
| CNN con estructura de clase | 0.705 | 0.708 | 0.659 |

Mejores clases por F1 en test: `pants` (0.889), `t-shirt` (0.833) y `shoes` (0.817). Clases más difíciles: `skirt` (0.391) y `outwear` (0.471).

### RNN


## Instrucciones de instalación y ejecución


## Conclusiones y aprendizajes

### MLP
- El MLP supera a la mediana y supera por muy poco a una regresión Ridge. Con pocos datos, un modelo más complejo aportó una mejora pequeña.
- El modelo presenta overfitting, y ninguna configuración lo eliminó.
- Los mayores errores se dieron en productos de precio atípico, como una máscara LED de 1900 USD.

### CNN
- Pasar de un modelo con subajuste a la estructura de clase con capa densa subió la exactitud de validación de 0.534 a 0.705, y en test se obtuvo 0.708, lo que indica buena generalización.
- A partir de la época 25 apareció sobreajuste, por lo que se conservó el mejor checkpoint.
- Los errores se concentran en prendas de forma parecida (`longsleeve` con `outwear`, `t-shirt` con `dress`, `pants` con `shorts`) y en la clase con menos ejemplos (`skirt`). Algunas etiquetas del dataset son ambiguas.