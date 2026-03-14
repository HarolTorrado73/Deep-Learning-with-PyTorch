# Redes Neuronales Profundas y Convolucionales con PyTorch

Repositorio de laboratorios prácticos sobre redes neuronales profundas y convolucionales con PyTorch. Todos los notebooks están traducidos al español y organizados por tema.

## Descripción

Este repositorio contiene implementaciones prácticas de conceptos fundamentales de Deep Learning usando **PyTorch**. Cubre desde redes neuronales profundas (fully connected) hasta redes neuronales convolucionales (CNN), incluyendo técnicas de regularización, inicialización de pesos y optimización.

## Requisitos

- Python 3.8+
- PyTorch 2.8.0
- torchvision 0.23.0
- matplotlib
- numpy
- pandas
- scipy (para notebooks de convolución)

### Instalación rápida

```bash
pip install torch==2.8.0+cpu torchvision==0.23.0+cpu torchaudio==2.8.0+cpu \
    --index-url https://download.pytorch.org/whl/cpu
pip install matplotlib numpy pandas scipy
```

## Estructura del Proyecto

```
redesProfundas/
│
├── README.md
├── SOLUCIONES_PROYECTO_FINAL.md
│
├── 8.1.1_Redes_Profundas_MNIST_2Capas.ipynb
├── 8.1.2_Redes_Profundas_ModuleList.ipynb
├── 8.2.1_Dropout_Clasificacion.ipynb
├── 8.2.2_Dropout_Regresion.ipynb
├── 8.3.1_Inicializacion_Pesos_Iguales.ipynb
├── 8.3.2_Inicializacion_Xavier.ipynb
├── 8.3.3_Inicializacion_He.ipynb
├── 8.4.1_Momentum_Funciones_Polinomiales.ipynb
├── 8.4.2_Redes_Neuronales_Momentum.ipynb
├── 8.5.1_Batch_Normalization_MNIST.ipynb
│
├── convolucionales/
│   ├── 9.1_Que_es_la_Convolucion.ipynb
│   ├── 9.2_Activacion_Max_Pooling.ipynb
│   ├── 9.3_Convolucion_Canales_Multiples.ipynb
│   ├── 9.4.1_CNN_Ejemplo_Simple.ipynb
│   ├── 9.4.2_CNN_Imagenes_Pequenas.ipynb
│   └── 9.4.3_CNN_BatchNorm.ipynb
│
└── proyectFinal/
    └── CNN_Clasificacion_Imagenes_Anime.ipynb
```

## Contenido por Módulos

### Módulo 8 - Redes Neuronales Profundas

| # | Notebook | Tema | Conceptos Clave |
|---|----------|------|-----------------|
| 8.1.1 | `Redes_Profundas_MNIST_2Capas` | Funciones de Activación | Sigmoid vs Tanh vs ReLU en MNIST con 2 capas ocultas |
| 8.1.2 | `Redes_Profundas_ModuleList` | Redes Más Profundas | `nn.ModuleList()`, clasificación multiclase (datos espirales) |
| 8.2.1 | `Dropout_Clasificacion` | Regularización | Dropout (p=0.5) para clasificación, comparación con/sin dropout |
| 8.2.2 | `Dropout_Regresion` | Regularización | Dropout aplicado a regresión, sobreajuste vs generalización |
| 8.3.1 | `Inicializacion_Pesos_Iguales` | Inicialización | Problema de inicializar todos los pesos iguales |
| 8.3.2 | `Inicializacion_Xavier` | Inicialización | Xavier vs Uniforme vs Default con activación Tanh |
| 8.3.3 | `Inicializacion_He` | Inicialización | He (Kaiming) vs Uniforme vs Default con activación ReLU |
| 8.4.1 | `Momentum_Funciones_Polinomiales` | Optimización | Puntos silla, mínimos locales, ruido y momentum en SGD |
| 8.4.2 | `Redes_Neuronales_Momentum` | Optimización | Momentum (0, 0.1, 0.2, 0.4, 0.5) en clasificación multiclase |
| 8.5.1 | `Batch_Normalization_MNIST` | Normalización | BatchNorm1d en redes fully connected, histogramas de activaciones |

### Módulo 9 - Redes Neuronales Convolucionales

| # | Notebook | Tema | Conceptos Clave |
|---|----------|------|-----------------|
| 9.1 | `Que_es_la_Convolucion` | Fundamentos | Conv2d, kernels, tamaño de salida, stride, zero padding |
| 9.2 | `Activacion_Max_Pooling` | Componentes CNN | Funciones de activación (ReLU) y MaxPool2d |
| 9.3 | `Convolucion_Canales_Multiples` | Canales | Múltiples entradas/salidas, detección de bordes |
| 9.4.1 | `CNN_Ejemplo_Simple` | CNN Completa | Clasificar líneas horizontales vs verticales (imágenes 11x11) |
| 9.4.2 | `CNN_Imagenes_Pequenas` | CNN + MNIST | 2 capas conv + fully connected, imágenes redimensionadas 16x16 |
| 9.4.3 | `CNN_BatchNorm` | CNN + BatchNorm | BatchNorm2d en capas convolucionales, convergencia acelerada |

### Proyecto Final

| Notebook | Tema | Conceptos Clave |
|----------|------|-----------------|
| `CNN_Clasificacion_Imagenes_Anime` | Clasificacion de imagenes | CNN completa para clasificar personajes de anime, dataset personalizado, entrenamiento y evaluacion |

---

## Conceptos Principales Cubiertos

### Funciones de Activación
- **Sigmoid**: Salida entre 0 y 1, problema del gradiente que desaparece
- **Tanh**: Salida entre -1 y 1, centrada en cero
- **ReLU**: max(0, x), resuelve el problema del gradiente que desaparece

### Regularización
- **Dropout**: Desactiva neuronas aleatoriamente durante el entrenamiento para prevenir sobreajuste

### Inicialización de Pesos
- **Pesos iguales**: Demuestra por qué NO funciona (simetría)
- **Xavier/Glorot**: Óptima para activaciones Tanh/Sigmoid
- **He/Kaiming**: Óptima para activaciones ReLU

### Optimización
- **SGD con Momentum**: Acelera convergencia, escapa de mínimos locales y puntos silla
- **Batch Normalization**: Normaliza activaciones intermedias, estabiliza y acelera el entrenamiento

### Redes Convolucionales
- **Convolución 2D**: Operación fundamental para procesamiento de imágenes
- **Max Pooling**: Reduce dimensionalidad preservando características importantes
- **Arquitectura CNN**: Conv -> ReLU -> Pool -> Conv -> ReLU -> Pool -> FC

## Cómo Usar Este Repositorio

1. Clona el repositorio:
   ```bash
   git clone <url-del-repositorio>
   cd redesProfundas
   ```

2. Instala las dependencias:
   ```bash
   pip install -r requirements.txt
   ```

3. Abre los notebooks en orden:
   - Comienza con el **Módulo 8** para fundamentos de redes profundas
   - Continúa con el **Módulo 9** para redes convolucionales
   - Revisa el **Proyecto Final** como evaluación integradora

4. Cada notebook incluye:
   - Explicaciones teóricas en español
   - Código ejecutable con PyTorch
   - Visualizaciones de resultados
   - Ejercicios de práctica con soluciones

## Autor

Material de estudio personal — Traducido y organizado al español por **HarolTorrado73**.

## Licencia

© 2026 HarolTorrado73. Todos los derechos reservados. Uso personal y educativo.
