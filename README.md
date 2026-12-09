# Proyecto Final: Introducción a Deep Learning

Ana Gabriela López Ortiz  
18002988  
PPDS - IA Machine Learning 

## Descripción
Este proyecto implementa tres arquitecturas de redes neuronales con PyTorch, todas con un hilo conductor de compras.

| Modelo | Tarea | Notebook |
|---|---|---|
| MLP | Predecir el precio de productos de skincare (regresión) | `notebooks/01_MLP.ipynb` |
| CNN | Clasificar imágenes de prendas de vestir en 10 categorías | `notebooks/02_CNN.ipynb` |
| RNN (LSTM) | Predecir si una reseña recomienda el producto (clasificación binaria de texto) | `notebooks/03_RNN.ipynb` |

## Estructura del repositorio
```
├── README.md
├── requirements.txt
├── data/
│   ├── product_info.csv
│   └── reviews_sample.csv
└── notebooks/
    ├── 01_MLP.ipynb
    ├── 02_CNN.ipynb
    └── 03_RNN.ipynb
```

## Datasets

### 1. Sephora Products and Skincare Reviews: Productos (MLP)
- **Fuente:** Kaggle, de Nady Inky. Los datos fueron recolectados de la tienda en línea de Sephora en marzo de 2023.
- **Archivo usado:** `product_info.csv`, con 8494 productos y 27 columnas. Se filtró la categoría Skincare (2420 productos).
- **Variable objetivo:** `log(1 + precio)`, porque el precio tiene una distribución muy sesgada.

### 2. Clothing Dataset Small (CNN)
- **Fuente:** Repositorio `clothing-dataset-small` de Alexey Grigorev en GitHub (licencia CC0, dominio público): https://github.com/alexeygrigorev/clothing-dataset-small
- **Contenido:** 3781 imágenes de prendas de vestir en 10 clases: `dress`, `hat`, `longsleeve`, `outwear`, `pants`, `shirt`, `shoes`, `shorts`, `skirt` y `t-shirt`.
- **Desbalance:** La clase más grande (`t-shirt`) tiene bastantes más imágenes que la más pequeña (`skirt`), por lo que se usó una pérdida ponderada por clase.
- **Preparación:** Se unieron las particiones originales y se volvieron a dividir de forma estratificada: 70 % train (2646 imágenes), 15 % validation (567) y 15 % test (568). Se verificó que no hubiera imágenes duplicadas entre particiones.
- **Obtención de los datos:** El notebook clona el repositorio automáticamente, por lo que las imágenes no se incluyen en este repositorio.

### 3. Sephora Products and Skincare Reviews: Reseñas (RNN)
- **Fuente:** El mismo dataset de Kaggle de Nady Inky que el MLP, pero un conjunto de archivos distinto: las reseñas de usuarios (texto libre en inglés), con otro tipo de dato y otra tarea.
- **Archivo usado:** A partir de `reviews_1250-end.csv` se eliminaron reseñas vacías, sin etiqueta o duplicadas y se tomó una muestra aleatoria de 30,000 reseñas (semilla 42), guardada en `data/reviews_sample.csv` con dos columnas: `review_text` e `is_recommended`. Se usó una muestra para que el archivo pese menos de 10 MB.
- **Variable objetivo:** `is_recommended` (1 = recomienda el producto, 0 = no lo recomienda). Hay desbalance: 81.2 % de reseñas recomiendan y 18.8 % no.
- **Entrada del modelo:** Solo el texto de la reseña. No se usa la calificación (`rating`), porque casi determina la recomendación.
- **División:** 70 % train (21,000), 15 % validation (4,500) y 15 % test (4,500), estratificada.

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

### RNN (LSTM)
- **Preprocesamiento:** texto en minúsculas, eliminación de enlaces y tokenización por palabras (se conservan "!" y "?"). El vocabulario se construye solo con el conjunto de entrenamiento (palabras con al menos 3 apariciones, 7,406 en total; el resto se representa como `<unk>`). Las reseñas se truncan o rellenan a 150 palabras, longitud que cubre el 95.7 % de las reseñas.
- **Arquitectura:** capa de embedding (100 dimensiones), LSTM de 64 unidades (se toma la salida del último paso real de cada reseña, ignorando el relleno), Dropout 0.4 y capa lineal de una neurona con sigmoide (783,161 parámetros).
- **Entrenamiento:** pérdida de entropía cruzada binaria, Adam (learning rate 0.001), recorte de gradientes (norma máxima 1.0), batch size de 128 y 10 épocas, guardando el mejor checkpoint según la pérdida de validación (época 10).
- **Evaluación:** exactitud, precisión, recall y F1 por clase, matriz de confusión y ejemplos de reseñas bien y mal clasificadas.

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

### RNN (conjunto de test)
| Modelo | Exactitud en validación | Exactitud en test | F1 macro (test) |
|---|---|---|---|
| Clase mayoritaria (siempre "recomienda") | 0.812 | 0.812 | No aplica |
| LSTM | 0.904 | 0.902 | 0.824 |

| Clase | Precisión | Recall | F1 |
|---|---|---|---|
| No recomienda (0) | 0.810 | 0.627 | 0.707 |
| Recomienda (1) | 0.918 | 0.966 | 0.941 |

## Instrucciones de instalación y ejecución

### Opción recomendada: Google Colab
1. Abrir el notebook deseado de la carpeta `notebooks/` en GitHub y usar la opción de abrir en Colab.
2. Activar la GPU: **Runtime → Change runtime type → T4 GPU** (recomendado para la CNN y la RNN).
3. Ejecutar todo: **Runtime → Run all**. Los notebooks `01_MLP` y `03_RNN` leen los datos directamente desde este repositorio, y `02_CNN` clona el dataset de imágenes al inicio, por lo que se necesita conexión a internet.

### Ejecución local
```bash
git clone https://github.com/analopez-24/machine-learning-project-2026.git
cd machine-learning-project-2026
python -m venv venv
source venv/bin/activate      # en Windows: venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```
Luego abrir los notebooks de la carpeta `notebooks/` y ejecútalos en orden. Los resultados pueden variar ligeramente según el hardware (CPU o GPU).

## Conclusiones y aprendizajes

### MLP
- El MLP supera a la mediana y supera por muy poco a una regresión Ridge. Con pocos datos, un modelo más complejo aportó una mejora pequeña.
- El modelo presenta overfitting, y ninguna configuración lo eliminó.
- Los mayores errores se dieron en productos de precio atípico, como una máscara LED de 1900 USD.

### CNN
- Pasar de un modelo con subajuste a la estructura de clase con capa densa subió la exactitud de validación de 0.534 a 0.705, y en test se obtuvo 0.708, lo que indica buena generalización.
- A partir de la época 25 apareció sobreajuste, por lo que se conservó el mejor checkpoint.
- Los errores se concentran en prendas de forma parecida (`longsleeve` con `outwear`, `t-shirt` con `dress`, `pants` con `shorts`) y en la clase con menos ejemplos (`skirt`). Algunas etiquetas del dataset son ambiguas.
- Como mejora posible quedan la transferencia de aprendizaje con una red preentrenada, mayor resolución y más aumento de datos.

### RNN
- La LSTM alcanzó 0.902 de exactitud en test, 9 puntos por encima de predecir siempre la clase mayoritaria (0.812), con buena generalización respecto a validación (0.904).
- La clase minoritaria ("no recomienda") tiene un recall de 0.627, porque el desbalance no se corrigió en la pérdida. Los errores se concentran en reseñas de sentimiento mixto.
- Se observó sobreajuste moderado a partir de la época 7.
- Como mejoras posibles quedan ponderar la pérdida por clase o ajustar el umbral de decisión, usar embeddings preentrenados, probar GRU o LSTM bidireccional y entrenar con más datos.