# Proyecto Final: Introducción a Deep Learning

Ana Gabriela López Ortiz  
18002988  
PPDS - IA Machine Learning 

## Descripción
Este proyecto implementa tres arquitecturas de redes neuronales profundas con PyTorch, todas con un hilo conductor de skincare y compras de belleza:

| Modelo | Tarea | Notebook |
|---|---|---|
| MLP | Predecir el precio de productos de skincare (regresión) | `notebooks/01_MLP.ipynb` |
| CNN | Clasificar imágenes de condiciones de la piel |  |
| RNN | Predecir si una reseña recomienda el producto |  |

## Estructura del repositorio
```
├── README.md
├── data/
│ └── product_info.csv
└── notebooks/
  └── 01_MLP.ipynb
```

## Datasets

### 1. Sephora Products and Skincare Reviews (MLP)
- **Fuente:** Kaggle, de Nady Inky. Los datos fueron recolectados de la tienda en línea de Sephora en marzo de 2023.
- **Archivo usado:** `product_info.csv`, con 8494 productos y 27 columnas. Se filtró la categoría Skincare (2420 productos).
- **Variable objetivo:** `log(1 + precio)`, porque el precio tiene una distribución muy sesgada.

### 2. Imágenes de condiciones de la piel (CNN)


### 3. Reseñas de Sephora (RNN)


## Modelos

### MLP
- **Variables de entrada:** tamaño, número de "me encanta", calificación, número de reseñas, características destacadas, número de ingredientes, banderas del producto, marca y categorías (144 columnas tras el preprocesamiento).
- **Preprocesamiento:** relleno con mediana, logaritmo en las variables sesgadas, estandarización y *one-hot encoding*. Todo se ajusta solo con el conjunto de entrenamiento.
- **División:** 70 % train, 15 % validation y 15 % test.
- **Arquitectura elegida:** capas ocultas de 256 y 128 neuronas con ReLU, dropout de 0.3 y una neurona de salida.
- **Entrenamiento:** Adam (learning rate 0.001, weight decay 0.0001), batch size de 64 y 100 épocas, guardando el mejor checkpoint según la loss de validación.
- **Experimentos:** se compararon seis configuraciones, variando arquitectura, dropout, weight decay y learning rate.

## Resultados

### MLP (conjunto de test)
| Modelo | MAE (USD) | RMSE (USD) | R² |
|---|---|---|---|
| Mediana | 33.63 | 108.63 | -0.001 |
| Ridge | 21.31 | 97.61 | 0.653 |
| MLP | 21.27 | 94.08 | 0.667 |

### CNN

### RNN

## Instrucciones de instalación y ejecución


## Conclusiones y aprendizajes

### MLP
- El MLP supera a la mediana y supera por muy poco a una regresión Ridge. Con pocos datos, un modelo más complejo aportó una mejora pequeña.
- El modelo presenta overfitting, y ninguna configuración lo eliminó.
- Los mayores errores se dieron en productos de precio atípico, como una máscara LED de 1900 USD.