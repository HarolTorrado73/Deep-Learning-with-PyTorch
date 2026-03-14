# Soluciones del Proyecto Final - Redes Neuronales Profundas con PyTorch

Este documento recopila las soluciones a los ejercicios de práctica de cada módulo del curso, junto con un proyecto final integrador que combina todos los conceptos aprendidos.

---

## Soluciones de Ejercicios por Módulo

### Ejercicio 8.1.2 - Red con tres capas ocultas (ModuleList)

**Enunciado**: Crear una red con tres capas ocultas, cada una con diez neuronas, y entrenarla usando el mismo proceso del laboratorio.

```python
Layers = [2, 10, 10, 10, 3]
model = Net(Layers)
learning_rate = 0.01
optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
train_loader = DataLoader(dataset=data_set, batch_size=20)
criterion = nn.CrossEntropyLoss()
LOSS = train(data_set, model, criterion, train_loader, optimizer, epochs=1000)
plot_decision_regions_3class(model, data_set)
```

**Explicacion**: Al añadir una tercera capa oculta, la red gana capacidad para modelar fronteras de decision mas complejas. Con los datos espirales de 3 clases, una red mas profunda puede aprender patrones no lineales mas sofisticados. Sin embargo, 10 neuronas por capa puede no ser suficiente para datos muy complejos, y 1000 epocas aseguran convergencia.

---

### Ejercicio 8.3.1 - Inicializacion con MSE Loss

**Enunciado**: Repetir el entrenamiento de la red con pesos iguales usando MSE como funcion de perdida en lugar de Cross-Entropy.

```python
learning_rate = 0.1
criterion_mse = nn.MSELoss()
model = Net(D_in, H, D_out)
optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
cost_mse = train(Y, X, model, optimizer, criterion_mse, epochs=1000)
plt.plot(cost_mse)
plt.xlabel('epoch')
plt.title('MSE loss')
```

**Explicacion**: Con MSE Loss, el problema de la inicializacion identica persiste: los gradientes para ambas neuronas ocultas seran iguales, por lo que los pesos se actualizan de manera identica. La red no puede aprender representaciones diferentes para cada neurona. La diferencia es que MSE puede converger de manera diferente a Cross-Entropy, pero el problema fundamental de simetria permanece.

---

### Ejercicio 8.4.1 - Comparacion de Momentum con Ruido

**Enunciado**: Crear dos optimizadores SGD con lr=0.001, uno sin momentum y otro con momentum=0.9. Usar `plot_fourth_order` con std=100.

```python
# Sin momentum
optimizer1 = torch.optim.SGD(w.parameters(), lr=0.001)
plot_fourth_order(w, optimizer1, std=100, color='black',
                  paramlabel='parameter values with optimizer 1')

# Con momentum
optimizer2 = torch.optim.SGD(w.parameters(), lr=0.001, momentum=0.9)
plot_fourth_order(w, optimizer2, std=100, color='red',
                  paramlabel='parameter values with optimizer 2', objfun=False)
```

**Explicacion**: Con std=100, el ruido es muy alto. Sin momentum, el optimizador oscila erráticamente y se queda atrapado en el mínimo local. Con momentum=0.9, el termino de momento acumula velocidad y ayuda a escapar del mínimo local a pesar del ruido extremo, demostrando la robustez del momentum ante gradientes ruidosos.

---

### Ejercicio 9.1 - Convolucion con kernel de ceros

**Enunciado**: Un kernel de ceros con kernel_size=3 se aplica a una imagen aleatoria. ¿Cuales son los valores de salida?

**Respuesta**: Como cada elemento del kernel es cero, y para cada salida la imagen se multiplica por el kernel, el resultado siempre es **cero**. Independientemente de los valores de la imagen de entrada, la salida sera un tensor de ceros.

```python
conv(Image)  # Tensor de ceros de forma (1, 1, 2, 2)
```

---

### Ejercicio 9.1 - Tamaño de salida con stride

**Enunciado**: Imagen de tamaño 4, kernel_size=2, stride=2. ¿Cual es el tamaño de la salida?

**Respuesta**:
```
M_new = (M - K) / stride + 1
M_new = (4 - 2) / 2 + 1
M_new = 2
```

La salida sera de tamaño **2x2**.

---

### Ejercicio 9.3 - Convolucion de dos canales con objetos separados

**Enunciado**: Producir el mismo resultado que una convolucion de dos canales usando dos objetos Conv2d separados.

```python
result = conv5(imageA) + conv6(imageB)
```

**Explicacion**: Una convolucion con dos canales de entrada es equivalente a aplicar una convolucion separada a cada canal y luego sumar los resultados. Esto demuestra la linealidad de la operacion de convolucion multicanal.

---

## Soluciones del Proyecto Final: CNN para Clasificacion de Imagenes de Anime

El proyecto final del curso consiste en construir una **Red Neuronal Convolucional** para clasificar imagenes de personajes de anime (Anastasia vs Takao). A continuacion se presentan las soluciones a los ejercicios propuestos.

---

### Ejercicio 1 - Cambiar la funcion de activacion a `leaky_relu`

**Enunciado**: Modificar la clase `AnimeCNNModified` para usar `leaky_relu` en lugar de `relu`.

```python
class AnimeCNNModified(nn.Module):
    def __init__(self):
        super(AnimeCNNModified, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, 1, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 16 * 16, 128)
        self.fc2 = nn.Linear(128, 2)
        
    def forward(self, x):
        x = self.pool(F.leaky_relu(self.conv1(x)))
        x = self.pool(F.leaky_relu(self.conv2(x)))
        x = x.view(-1, 64 * 16 * 16)
        x = F.leaky_relu(self.fc1(x))
        x = self.fc2(x)
        return x
```

**Explicacion**: `leaky_relu` permite un pequeno gradiente cuando la neurona no esta activa (valores negativos), en lugar de cortarlo a cero como hace `relu`. Esto ayuda a evitar el problema de "neuronas muertas" donde una neurona deja de aprender permanentemente.

---

### Ejercicio 2 - Aumentar el numero de epocas

**Enunciado**: Incrementar el numero de epocas y observar la perdida de entrenamiento y validacion.

```python
num_epochs = 10  # Aumentado de 5 a 10
```

**Explicacion**: Al aumentar las epocas, la perdida de entrenamiento continua disminuyendo. Sin embargo, despues de cierto punto, la perdida de validacion puede empezar a aumentar (sobreajuste). Esto es especialmente comun con datasets pequenos como este (solo 100 imagenes). El punto optimo suele estar alrededor de 7-10 epocas para este dataset.

---

### Ejercicio 3 - Usar diferentes clases de personajes

**Enunciado**: Entrenar el modelo con personajes diferentes (arcueid_brunestud y yukinoshita_yukino).

```python
# Cargar nuevo dataset
dataset = AnimeDataset(images, transform=transform,
                       classes=['arcueid_brunestud', 'yukinoshita_yukino'])

# Dividir en entrenamiento y validacion
seed = 42
np.random.seed(seed)
torch.manual_seed(seed)
indices = list(range(len(dataset)))
train_indices, val_indices = train_test_split(indices, test_size=0.2, random_state=seed)

train_sampler = SubsetRandomSampler(train_indices)
val_sampler = SubsetRandomSampler(val_indices)

train_loader = DataLoader(dataset, batch_size=8, sampler=train_sampler)
val_loader = DataLoader(dataset, batch_size=20, sampler=val_sampler)

# Crear y entrenar nuevo modelo
model_new_dataset = AnimeCNN()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model_new_dataset.parameters(), lr=0.001)

num_epochs = 5
for epoch in range(num_epochs):
    model_new_dataset.train()
    running_loss = 0.0
    for i, data in enumerate(train_loader, 0):
        inputs, labels = data
        optimizer.zero_grad()
        outputs = model_new_dataset(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    
    train_loss = running_loss / len(train_loader)
    
    model_new_dataset.eval()
    val_loss = 0.0
    with torch.no_grad():
        for data in val_loader:
            inputs, labels = data
            outputs = model_new_dataset(inputs)
            loss = criterion(outputs, labels)
            val_loss += loss.item()
    
    val_loss = val_loss / len(val_loader)
    print(f'Epoca {epoch + 1}, Perdida Entrenamiento: {train_loss:.4f}, '
          f'Perdida Validacion: {val_loss:.4f}')
```

**Explicacion**: Al cambiar las clases de personajes, el modelo debe aprender nuevas caracteristicas discriminativas. La dificultad de la clasificacion depende de que tan visualmente distintos sean los personajes. El mismo pipeline funciona para cualquier par de personajes del dataset.

---

## Proyecto Integrador Avanzado (Opcional)

### Objetivo

Construir un clasificador de digitos MNIST que combine las mejores tecnicas aprendidas en el curso para lograr la mayor precision posible.

### Arquitectura Propuesta

```python
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.datasets as dsets
import matplotlib.pyplot as plt

class ProyectoFinal_CNN(nn.Module):
    """
    CNN optimizada para MNIST combinando:
    - Inicializacion He (para ReLU)
    - Batch Normalization (convergencia rapida)
    - Dropout (regularizacion)
    - Momentum en SGD (optimizacion robusta)
    """

    def __init__(self, num_clases=10):
        super(ProyectoFinal_CNN, self).__init__()

        # Bloque Convolucional 1
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=16, kernel_size=5, padding=2)
        nn.init.kaiming_uniform_(self.conv1.weight, nonlinearity='relu')
        self.bn1 = nn.BatchNorm2d(16)
        self.pool1 = nn.MaxPool2d(kernel_size=2)

        # Bloque Convolucional 2
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=5, padding=2)
        nn.init.kaiming_uniform_(self.conv2.weight, nonlinearity='relu')
        self.bn2 = nn.BatchNorm2d(32)
        self.pool2 = nn.MaxPool2d(kernel_size=2)

        # Capas Fully Connected
        self.dropout = nn.Dropout(p=0.5)
        self.fc1 = nn.Linear(32 * 4 * 4, 128)
        nn.init.kaiming_uniform_(self.fc1.weight, nonlinearity='relu')
        self.bn_fc = nn.BatchNorm1d(128)
        self.fc2 = nn.Linear(128, num_clases)

    def forward(self, x):
        # Bloque 1: Conv -> BatchNorm -> ReLU -> MaxPool
        x = self.conv1(x)
        x = self.bn1(x)
        x = torch.relu(x)
        x = self.pool1(x)

        # Bloque 2: Conv -> BatchNorm -> ReLU -> MaxPool
        x = self.conv2(x)
        x = self.bn2(x)
        x = torch.relu(x)
        x = self.pool2(x)

        # Aplanar
        x = x.view(x.size(0), -1)

        # Fully Connected con Dropout y BatchNorm
        x = self.dropout(x)
        x = self.fc1(x)
        x = self.bn_fc(x)
        x = torch.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)

        return x
```

### Configuracion del Entrenamiento

```python
# Preparacion de datos
IMAGE_SIZE = 16
composed = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor()
])

train_dataset = dsets.MNIST(root='./data', train=True, download=True, transform=composed)
validation_dataset = dsets.MNIST(root='./data', train=False, download=True, transform=composed)

train_loader = torch.utils.data.DataLoader(dataset=train_dataset, batch_size=100, shuffle=True)
validation_loader = torch.utils.data.DataLoader(dataset=validation_dataset, batch_size=5000, shuffle=False)

# Modelo y optimizacion
model = ProyectoFinal_CNN()
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
```

### Bucle de Entrenamiento

```python
def entrenar_modelo(model, criterion, train_loader, validation_loader, optimizer, epochs=10):
    resultados = {'perdida_entrenamiento': [], 'precision_validacion': []}
    N_test = len(validation_dataset)

    for epoch in range(epochs):
        model.train()
        perdida_epoch = 0

        for x, y in train_loader:
            optimizer.zero_grad()
            z = model(x)
            loss = criterion(z, y)
            loss.backward()
            optimizer.step()
            perdida_epoch += loss.item()

        resultados['perdida_entrenamiento'].append(perdida_epoch)

        # Evaluacion
        model.eval()
        correct = 0
        with torch.no_grad():
            for x_test, y_test in validation_loader:
                z = model(x_test)
                _, yhat = torch.max(z, 1)
                correct += (yhat == y_test).sum().item()

        precision = 100 * correct / N_test
        resultados['precision_validacion'].append(precision)
        print(f"Epoca {epoch+1}/{epochs} - Perdida: {perdida_epoch:.4f} - Precision: {precision:.2f}%")

    return resultados

# Entrenar
resultados = entrenar_modelo(model, criterion, train_loader, validation_loader, optimizer, epochs=10)
```

### Visualizacion de Resultados

```python
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.plot(resultados['perdida_entrenamiento'], 'r-')
ax1.set_xlabel('Epoca')
ax1.set_ylabel('Perdida de Entrenamiento')
ax1.set_title('Perdida durante el Entrenamiento')

ax2.plot(resultados['precision_validacion'], 'b-')
ax2.set_xlabel('Epoca')
ax2.set_ylabel('Precision (%)')
ax2.set_title('Precision en Validacion')

plt.tight_layout()
plt.show()

print(f"\nPrecision final en validacion: {resultados['precision_validacion'][-1]:.2f}%")
```

### Justificacion de Decisiones de Diseño

| Tecnica | Razon | Notebook de Referencia |
|---------|-------|----------------------|
| **Inicializacion He** | Optima para ReLU, evita gradientes que explotan/desaparecen | 8.3.3 |
| **Batch Normalization** | Estabiliza el entrenamiento, permite learning rates mas altos | 8.5.1 y 9.4.3 |
| **Dropout (p=0.5)** | Previene sobreajuste en las capas fully connected | 8.2.1 y 8.2.2 |
| **SGD con Momentum (0.9)** | Convergencia mas rapida, escapa minimos locales | 8.4.1 y 8.4.2 |
| **ReLU** | Mejor rendimiento que Sigmoid/Tanh en redes profundas | 8.1.1 |
| **2 capas convolucionales** | Extrae caracteristicas jerarquicas de las imagenes | 9.4.2 |
| **MaxPool2d** | Reduce dimensionalidad, invarianza a traslaciones | 9.2 |

### Resultados Esperados

Con esta configuracion, se espera alcanzar:
- **Precision en validacion**: ~97-98% con imagenes de 16x16
- **Convergencia**: en menos de 10 epocas gracias a BatchNorm y momentum
- **Generalizacion**: buena gracias al Dropout y la regularizacion implicita de BatchNorm

### Posibles Mejoras

1. **Data Augmentation**: Rotaciones aleatorias, traslaciones y escalado para mejorar generalizacion
2. **Learning Rate Scheduler**: Reducir la tasa de aprendizaje conforme avanza el entrenamiento
3. **Imagenes de tamaño completo** (28x28): Mayor resolucion para mejor precision
4. **Optimizer Adam**: Podria converger mas rapido que SGD+Momentum
5. **Mas capas convolucionales**: Arquitectura mas profunda para extraer mas caracteristicas

---

## Resumen de Conceptos Clave

### Lo que aprendimos en este curso:

1. **Funciones de Activacion**: ReLU supera a Sigmoid y Tanh en redes profundas porque no sufre del problema del gradiente que desaparece.

2. **Regularizacion con Dropout**: Apagar neuronas aleatoriamente durante el entrenamiento fuerza a la red a aprender representaciones mas robustas.

3. **Inicializacion importa**: Pesos iguales = red no aprende. Xavier para Tanh, He para ReLU.

4. **Momentum**: Acelera SGD y ayuda a escapar de minimos locales y puntos silla.

5. **Batch Normalization**: Normalizar las activaciones intermedias estabiliza y acelera drasticamente el entrenamiento.

6. **CNNs**: Las convoluciones preservan la estructura espacial de las imagenes y requieren muchos menos parametros que las redes fully connected.

7. **Arquitectura CNN tipica**: La combinacion Conv -> Activacion -> Pool forma el bloque basico que se repite antes de las capas fully connected.
