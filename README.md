# 🥑 Avocado Leaf Classifier

Sistema de clasificación de hojas de aguacate mediante aprendizaje profundo, utilizando redes neuronales convolucionales (CNN), MobileNetV2, TensorFlow, Streamlit y Docker.

## 1. Descripción del proyecto

Este proyecto desarrolla un sistema de clasificación binaria de imágenes de hojas de aguacate para identificar características visuales asociadas con dos categorías:

- **Healthy:** hojas aparentemente sanas.
- **Disease:** hojas con características visuales asociadas con enfermedades.

Se entrenaron y evaluaron dos arquitecturas de aprendizaje profundo: una CNN básica y MobileNetV2 mediante transferencia de aprendizaje y ajuste fino (*fine-tuning*).

El modelo seleccionado se integró en una aplicación web desarrollada con Streamlit y posteriormente se implementó mediante Docker.

## 2. Dataset

Se utilizó el conjunto de imágenes de hojas de aguacate de KKotagiri.

| Característica | Valor |
|---|---|
| Total de imágenes | 435 |
| Healthy | 219 |
| Disease | 216 |
| Formato | JPEG |
| Clases | 2 |
| Imágenes dañadas | 0 |
| Duplicados exactos adicionales | 0 |

### División del conjunto de datos

| Conjunto | Healthy | Disease | Total |
|---|---:|---:|---:|
| Entrenamiento | 153 | 151 | 304 |
| Validación | 33 | 32 | 65 |
| Prueba | 33 | 33 | 66 |
| **Total** | **219** | **216** | **435** |

## 3. Modelos implementados

### CNN básica

Se desarrolló una red neuronal convolucional como modelo de referencia para la clasificación binaria.

### MobileNetV2

Se implementó MobileNetV2 mediante transferencia de aprendizaje y posteriormente se realizó un proceso de ajuste fino para adaptar el modelo al conjunto de imágenes.

Esta arquitectura fue seleccionada para la aplicación web.

## 4. Resultados experimentales

### MobileNetV2

| Métrica | Resultado |
|---|---:|
| Accuracy | 71.21% |
| Precision | 67.56% |
| Recall | 81.82% |
| F1-score | 73.97% |

Las métricas de precisión, sensibilidad y F1 corresponden a la clase positiva utilizada durante la evaluación.

El conjunto de prueba contiene 66 imágenes, distribuidas equitativamente entre ambas clases.

### Comparación entre CNN básica y MobileNetV2

Se evaluaron ambos modelos utilizando un conjunto de prueba
de 66 imágenes, con 33 muestras por clase.

| Métrica | CNN básica | MobileNetV2 |
|---|---:|---:|
| Accuracy | 45.45% | 71.21% |
| Precision | 45.16% | 67.50% |
| Recall | 42.42% | 81.82% |
| F1-score | 43.75% | 73.97% |

![Comparación de modelos](results/comparison/model_comparison.png)

MobileNetV2 obtuvo un mejor rendimiento en todas las métricas
evaluadas, con una mejora de 25.76 puntos porcentuales en
exactitud respecto a la CNN básica.

### Matrices de confusión

**CNN básica**

![Matriz de confusión CNN](results/cnn/confusion_matrix.png)

**MobileNetV2**

![Matriz de confusión MobileNetV2](results/mobilenetv2/confusion_matrix.png)

### Curvas de entrenamiento

**CNN básica**

![Entrenamiento CNN](results/cnn/training_curves.png)

**MobileNetV2**

![Entrenamiento MobileNetV2](results/mobilenetv2/training_curves.png)


## 5. Tecnologías utilizadas

- Python 3.11
- TensorFlow 2.16.2
- MobileNetV2
- Streamlit 1.35.0
- NumPy
- Pillow
- Docker Engine
- Git y GitHub
- Visual Studio Code

## 6. Estructura del proyecto

```text
avocado-leaf-classifier/
├── app/
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── notebooks/
├── results/
├── src/
├── tests/
├── Dockerfile
├── .dockerignore
├── .gitignore
├── requirements.txt
├── requirements-docker.txt
└── README.md
```

## 7. Ejecución local

Crear y activar un entorno virtual de Python e instalar las dependencias correspondientes.

Ejecutar la aplicación mediante:

```bash
python -m streamlit run app/app.py
```

Acceder desde el navegador a:

http://localhost:8501

## 8. Ejecución con Docker

Construir la imagen:

```bash
docker build -t avocado-leaf-classifier:1.0 .
```

Ejecutar el contenedor:

```bash
docker run --rm -p 8501:8501 avocado-leaf-classifier:1.0
```

Abrir:

http://localhost:8501

**Nota:** La construcción requiere que el archivo `models/mobilenet_final.keras` esté disponible localmente. **Este archivo no se distribuye actualmente mediante el repositorio**.

## 9. Limitaciones

El proyecto utiliza un conjunto de datos relativamente pequeño, por lo que la capacidad de generalización del modelo requiere evaluaciones adicionales.

Los resultados de clasificación representan predicciones estadísticas y no deben interpretarse como diagnósticos fitosanitarios definitivos.

## 10. Autor

José Alejandro Morales Munguía. 

Proyecto académico de clasificación de imágenes mediante aprendizaje profundo y redes neuronales.

Desarrollado como parte de actividades de formación en inteligencia artificial.
