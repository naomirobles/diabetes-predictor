# 🏥 Sistema de Predicción de Diabetes

Sistema de predicción de diabetes basado en Machine Learning que utiliza múltiples modelos en paralelo para ofrecer predicciones precisas y confiables. Incluye una interfaz web interactiva desarrollada con Streamlit.

## 📋 Descripción

Este proyecto implementa un sistema de predicción de diabetes que:
- Utiliza **6 modelos de Machine Learning** diferentes (Random Forest, XGBoost, SVM, Logistic Regression, Neural Network, Gradient Boosting)
- Realiza predicciones en **paralelo** usando Threading para optimizar el rendimiento
- Proporciona análisis de importancia de características
- Incluye visualizaciones interactivas con Plotly
- Ofrece recomendaciones médicas basadas en el nivel de riesgo

## 🗂️ Estructura del Proyecto

```
diabetes-predictor/
│
├── data/
│   └── diabetes.csv              # Dataset Pima Indians Diabetes
│
├── models/
│   ├── train_models.py           # Script para entrenar los modelos
│   ├── predictor.py              # Predictor paralelo con Threading
│   └── saved_models/             # Modelos entrenados guardados
│       ├── random_forest.pkl
│       ├── xgboost.pkl
│       ├── svm.pkl
│       ├── logistic_regression.pkl
│       ├── neural_network.pkl
│       ├── gradient_boosting.pkl
│       └── scaler.pkl
│
├── utils/
│   ├── preprocessing.py          # Funciones de preprocesamiento
│   └── visualizations.py         # Gráficos y visualizaciones
│
├── app.py                        # Aplicación principal Streamlit
├── requirements.txt              # Dependencias del proyecto
└── README.md                     # Este archivo
```

## 🔧 Requisitos Previos

- Python 3.8 - 3.10 (recomendado: **Python 3.10**)
- pip (gestor de paquetes de Python)
- Conda (opcional, pero recomendado)

## 🚀 Instalación y Configuración

### Opción 1: Usando Conda (Recomendado)

#### 1. Crear un ambiente virtual con Conda

```bash
# Crear ambiente nuevo con Python 3.10
conda create -n diabetes-pred python=3.10

# Activar el ambiente
conda activate diabetes-pred

# Verificar que estés en el ambiente correcto
conda info --envs
# Deberías ver un asterisco (*) junto a diabetes-pred
```

#### 2. Instalar los paquetes necesarios

```bash
# Instalar paquetes principales desde conda
conda install numpy pandas scikit-learn matplotlib seaborn jupyter

# Instalar paquetes adicionales con pip
pip install streamlit plotly xgboost imbalanced-learn shap
```

#### 3. Verificar la instalación

```bash
# Verificar que Streamlit se instaló correctamente
streamlit --version

# Verificar Python
python --version
```

### Opción 2: Usando venv (Alternativa)

#### 1. Crear un ambiente virtual con venv

```bash
# Crear ambiente virtual
python -m venv venv

# Activar el ambiente
# En Windows:
venv\Scripts\activate
# En Linux/Mac:
source venv/bin/activate
```

#### 2. Instalar las dependencias

```bash
# Actualizar pip
python -m pip install --upgrade pip

# Instalar todas las dependencias desde requirements.txt
pip install -r requirements.txt
```

## 🎯 Cómo Ejecutar el Proyecto

### Paso 1: Entrenar los Modelos

Antes de ejecutar la aplicación por primera vez, necesitas entrenar los modelos:

```bash
# Asegúrate de estar en el directorio del proyecto
cd diabetes-predictor

# Ejecutar el script de entrenamiento
python models/train_models.py
```

Este proceso:
- Cargará el dataset de diabetes
- Entrenará 6 modelos diferentes con optimización de hiperparámetros
- Guardará los modelos en `models/saved_models/`
- Tomará aproximadamente 2-5 minutos dependiendo de tu hardware

### Paso 2: Ejecutar la Aplicación Streamlit

Una vez entrenados los modelos, ejecuta la aplicación:

```bash
# Ejecutar Streamlit
streamlit run app.py
```

La aplicación se abrirá automáticamente en tu navegador en:
```
http://localhost:8501
```

Si no se abre automáticamente, copia y pega la URL en tu navegador.

## 📊 Uso de la Aplicación

### 1. Ingresar Datos del Paciente

En la barra lateral izquierda, ingresa los siguientes datos:
- **Embarazos**: Número de veces embarazada
- **Glucosa**: Concentración de glucosa en plasma (mg/dL)
- **Presión Arterial**: Presión arterial diastólica (mm Hg)
- **Grosor de Piel**: Grosor del pliegue cutáneo tricipital (mm)
- **Insulina**: Insulina sérica en 2 horas (μU/mL)
- **BMI**: Índice de masa corporal
- **Factor Hereditario**: Función de pedigrí de diabetes
- **Edad**: Años

### 2. Realizar Predicción

- Clic en **"🔍 Predecir"** para obtener el análisis de riesgo
- El sistema mostrará:
  - Predicción ensemble (combinación de todos los modelos)
  - Confianza del sistema
  - Comparación entre modelos
  - Importancia de características
  - Recomendaciones médicas personalizadas

### 3. Comparar Rendimiento

- Clic en **"⚡ Comparar Threading"** para ver:
  - Comparación de velocidad: paralelo vs secuencial
  - Speedup obtenido
  - Análisis de rendimiento

## 📦 Dependencias Principales

| Paquete | Versión Mínima | Propósito |
|---------|---------------|-----------|
| streamlit | ≥1.28.0 | Interfaz web interactiva |
| pandas | ≥1.5.0 | Manipulación de datos |
| numpy | ≥1.24.0 | Operaciones numéricas |
| scikit-learn | ≥1.3.0 | Modelos de ML |
| xgboost | ≥2.0.0 | Modelo XGBoost |
| plotly | ≥5.17.0 | Visualizaciones interactivas |
| imbalanced-learn | ≥0.11.0 | Balanceo de clases (SMOTE) |
| shap | ≥0.43.0 | Interpretabilidad de modelos |
| matplotlib | ≥3.7.0 | Gráficos |
| seaborn | ≥0.12.0 | Visualizaciones estadísticas |

## 🎨 Características del Sistema

### Modelos Implementados
1. **Random Forest**: Ensemble de árboles de decisión
2. **XGBoost**: Gradient Boosting optimizado
3. **SVM**: Support Vector Machine
4. **Logistic Regression**: Regresión logística
5. **Neural Network**: Red neuronal multicapa
6. **Gradient Boosting**: Gradient Boosting clásico

### Procesamiento Paralelo
- Utiliza `ThreadPoolExecutor` de Python
- Ejecuta los 6 modelos simultáneamente
- Reduce el tiempo de predicción significativamente

### Visualizaciones
- **Gauge Chart**: Medidor de riesgo visual
- **Comparación de Modelos**: Gráfico de barras interactivo
- **Importancia de Características**: Análisis de variables
- **Radar Chart**: Comparación con valores promedio
- **Análisis de Rendimiento**: Threading vs Secuencial

## 🔍 Solución de Problemas

### Error: "No module named 'streamlit'"
```bash
# Asegúrate de estar en el ambiente virtual correcto
conda activate diabetes-pred
# o
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# Reinstalar streamlit
pip install streamlit
```

### Error: "Error cargando modelos"
```bash
# Primero entrena los modelos
python models/train_models.py
```

### Error: "FileNotFoundError: data/diabetes.csv"
```bash
# Verifica que estés en el directorio correcto
cd diabetes-predictor
# Verifica que el archivo existe
ls data/diabetes.csv  # Linux/Mac
dir data\diabetes.csv  # Windows
```

### La aplicación no se abre en el navegador
```bash
# Abre manualmente esta URL en tu navegador
http://localhost:8501
```

## 🧪 Datos de Prueba

Puedes usar estos valores de ejemplo para probar la aplicación:

**Caso de Bajo Riesgo:**
- Embarazos: 1
- Glucosa: 85
- Presión: 66
- Grosor: 29
- Insulina: 0
- BMI: 26.6
- Factor Hereditario: 0.35
- Edad: 31

**Caso de Alto Riesgo:**
- Embarazos: 6
- Glucosa: 148
- Presión: 72
- Grosor: 35
- Insulina: 0
- BMI: 33.6
- Factor Hereditario: 0.627
- Edad: 50

## ⚠️ Advertencias

- Este sistema es **solo para fines educativos y de investigación**
- **NO reemplaza** el diagnóstico médico profesional
- Siempre consulta con un profesional de la salud certificado
- Los modelos están entrenados con el dataset Pima Indians Diabetes

## 📄 Licencia

Este proyecto es de código abierto para fines educativos.

## 🤝 Contribuciones

Las contribuciones son bienvenidas. Si encuentras algún error o tienes sugerencias:
1. Abre un issue
2. Envía un pull request
3. Contacta al desarrollador

## 📧 Contacto

Para preguntas o sugerencias sobre el proyecto, abre un issue en el repositorio.

---

**Desarrollado con ❤️ usando Python, Streamlit y Machine Learning**
