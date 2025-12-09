import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import sys
sys.path.append('.')

from models.predictor import ParallelPredictor
from utils.visualizations import (
    create_gauge_chart,
    create_model_comparison_chart,
    create_feature_importance_chart,
    create_radar_chart,
    create_performance_comparison_chart
)

# Configuración de página
st.set_page_config(
    page_title="Diabetes Prediction System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS personalizado
st.markdown("""
<style>
    .main {
        padding: 0rem 1rem;
    }
    .stMetric {
        background-color: var(--secondary-background-color);
        padding: 15px;
        border-radius: 10px;
        box-shadow: 2px 2px 5px rgba(0,0,0,0.1);
    }
    h1 {
        color: var(--primary-color);
        text-align: center;
        padding: 20px 0;
    }
    .stButton>button {
        width: 100%;
        background-color: #1f77b4;
        color: white;
        font-weight: bold;
        border-radius: 10px;
        padding: 10px;
    }
    .stButton>button:hover {
        background-color: #0d5a8f;
    }
    .info-box {
        background-color: var(--secondary-background-color);
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
    }
</style>
""", unsafe_allow_html=True)

# Inicializar predictor
@st.cache_resource
def load_predictor():
    return ParallelPredictor()

try:
    predictor = load_predictor()
    models_loaded = True
except Exception as e:
    models_loaded = False
    st.error(f"⚠️ Error cargando modelos: {e}")
    st.info("💡 Ejecuta primero: `python models/train_models.py`")

# Feature names
FEATURE_NAMES = [
    'Pregnancies', 'Glucose', 'BloodPressure', 
    'SkinThickness', 'Insulin', 'BMI', 
    'DiabetesPedigreeFunction', 'Age'
]

FEATURE_NAMES_ES = [
    'Embarazos', 'Glucosa', 'Presión Arterial',
    'Grosor de Piel', 'Insulina', 'BMI',
    'Factor Hereditario', 'Edad'
]

# Header
st.title("🏥 Sistema de Predicción de Diabetes")
st.markdown("### Análisis Multi-Modelo con Procesamiento Paralelo")

# Sidebar para inputs
with st.sidebar:
    st.header("📋 Datos del Paciente")
    st.markdown("---")
    
    pregnancies = st.number_input(
        "👶 Número de Embarazos", 
        min_value=0, max_value=20, value=1,
        help="Número de veces que ha estado embarazada"
    )
    
    glucose = st.slider(
        "🩸 Glucosa en Plasma (mg/dL)", 
        min_value=0, max_value=200, value=120,
        help="Concentración de glucosa en plasma 2h después de carga oral de glucosa"
    )
    
    blood_pressure = st.slider(
        "💉 Presión Arterial Diastólica (mm Hg)", 
        min_value=0, max_value=140, value=70
    )
    
    skin_thickness = st.slider(
        "📏 Grosor del Pliegue Cutáneo Tricipital (mm)", 
        min_value=0, max_value=100, value=20
    )
    
    insulin = st.slider(
        "💊 Insulina Sérica (μU/mL)", 
        min_value=0, max_value=900, value=80,
        help="Nivel de insulina sérica en 2 horas"
    )
    
    bmi = st.slider(
        "⚖️ Índice de Masa Corporal (BMI)", 
        min_value=10.0, max_value=70.0, value=25.0, step=0.1,
        help="Peso en kg / (altura en m)²"
    )
    
    dpf = st.slider(
        "🧬 Factor de Función de Pedigrí de Diabetes", 
        min_value=0.0, max_value=2.5, value=0.5, step=0.01,
        help="Función que representa la historia familiar de diabetes"
    )
    
    age = st.number_input(
        "🎂 Edad (años)", 
        min_value=18, max_value=100, value=30
    )
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    with col1:
        predict_button = st.button("🔍 Predecir", type="primary", use_container_width=True)
    with col2:
        compare_button = st.button("⚡ Comparar Threading", use_container_width=True)

# Valores de entrada
input_data = np.array([[
    pregnancies, glucose, blood_pressure, skin_thickness,
    insulin, bmi, dpf, age
]])

# Valores promedio para comparación
avg_values = np.array([3.8, 120.9, 69.1, 20.5, 79.8, 31.99, 0.47, 33.2])

# Main content
if not models_loaded:
    st.warning("⚠️ Los modelos no están cargados. Entrena primero los modelos.")
    st.stop()

if predict_button:
    with st.spinner("🔄 Procesando con múltiples modelos en paralelo..."):
        # Predicción
        results = predictor.predict_parallel(input_data)
        
        predictions = results['individual_predictions']
        ensemble = results['ensemble_prediction']
        confidence = results['confidence']
        
        # Guardar en session_state para persistencia
        st.session_state['results'] = results
        st.session_state['input_data'] = input_data
        
    st.success("✅ Análisis completado")
    
    # Métricas principales
    st.markdown("---")
    st.subheader("📊 Resultados del Análisis")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        risk_level = "🔴 Alto" if ensemble > 0.7 else "🟡 Medio" if ensemble > 0.4 else "🟢 Bajo"
        st.metric(
            "🎯 Riesgo Ensemble",
            f"{ensemble*100:.1f}%",
            delta=risk_level
        )
    
    with col2:
        st.metric(
            "🎲 Confianza del Sistema",
            f"{confidence*100:.1f}%"
        )
    
    with col3:
        best_model = max(predictions.items(), key=lambda x: x[1])
        st.metric(
            "🏆 Mejor Modelo",
            best_model[0].replace('_', ' ').title(),
            delta=f"{best_model[1]*100:.1f}%"
        )
    
    with col4:
        st.metric(
            "⚡ Tiempo Total",
            f"{results['total_time']*1000:.2f}ms"
        )
    
    # Visualizaciones principales
    col_left, col_right = st.columns(2)
    
    with col_left:
        # Gauge chart
        fig_gauge = create_gauge_chart(ensemble)
        st.plotly_chart(fig_gauge, use_container_width=True)
    
    with col_right:
        # Comparación de modelos
        fig_comparison = create_model_comparison_chart(predictions)
        st.plotly_chart(fig_comparison, use_container_width=True)
    
    # Feature importance
    st.markdown("---")
    st.subheader("🔍 Análisis de Variables")
    
    importances = predictor.get_feature_importance(FEATURE_NAMES)
    if importances:
        fig_importance = create_feature_importance_chart(
            importances, 
            input_data[0], 
            FEATURE_NAMES_ES
        )
        st.plotly_chart(fig_importance, use_container_width=True)
    
    # Radar chart
    fig_radar = create_radar_chart(input_data[0], FEATURE_NAMES_ES, avg_values)
    st.plotly_chart(fig_radar, use_container_width=True)
    
    # Recomendaciones
    st.markdown("---")
    st.subheader("💡 Recomendaciones Médicas")
    
    if ensemble > 0.7:
        st.error("""
        ### ⚠️ Alto Riesgo Detectado
        - **Acción inmediata**: Consultar con un endocrinólogo
        - **Pruebas recomendadas**: HbA1c, glucosa en ayunas
        - **Monitoreo**: Revisar niveles de glucosa diariamente
        """)
    elif ensemble > 0.4:
        st.warning("""
        ### ⚡ Riesgo Moderado
        - **Acción**: Chequeo médico preventivo en 1-2 meses
        - **Estilo de vida**: Aumentar actividad física (150 min/semana)
        - **Dieta**: Reducir azúcares simples, aumentar fibra
        """)
    else:
        st.success("""
        ### ✅ Bajo Riesgo
        - **Mantener**: Hábitos saludables actuales
        - **Prevención**: Chequeos anuales de rutina
        - **Recomendación**: Ejercicio regular y dieta balanceada
        """)
    
    # Detalles técnicos (expandible)
    with st.expander("🔧 Detalles Técnicos del Análisis"):
        st.json(results)

# Comparación de threading
if compare_button:
    with st.spinner("⚡ Comparando rendimiento paralelo vs secuencial..."):
        # Múltiples ejecuciones para promedio
        parallel_times = []
        sequential_times = []
        
        for _ in range(10):
            # Paralelo
            result_parallel = predictor.predict_parallel(input_data)
            parallel_times.append(result_parallel['total_time'])
            
            # Secuencial
            result_sequential = predictor.predict_sequential(input_data)
            sequential_times.append(result_sequential['total_time'])
        
        avg_parallel = np.mean(parallel_times)
        avg_sequential = np.mean(sequential_times)
        speedup = avg_sequential / avg_parallel
    
    st.markdown("---")
    st.subheader("⚡ Análisis de Rendimiento: Threading")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric(
            "🐌 Tiempo Secuencial",
            f"{avg_sequential*1000:.2f}ms"
        )
    
    with col2:
        st.metric(
            "⚡ Tiempo Paralelo",
            f"{avg_parallel*1000:.2f}ms",
            delta=f"-{((avg_sequential-avg_parallel)/avg_sequential*100):.1f}%"
        )
    
    with col3:
        st.metric(
            "🚀 Speedup",
            f"{speedup:.2f}x"
        )
    
    # Gráfico de comparación
    fig_perf = create_performance_comparison_chart(
        avg_parallel, 
        avg_sequential,
        len(predictor.models)
    )
    st.plotly_chart(fig_perf, use_container_width=True)
    
    # Explicación
    st.info(f"""
    **¿Por qué el speedup no es {len(predictor.models)}x?**
    
    - **Overhead de threading**: Crear y sincronizar threads toma tiempo
    - **GIL en Python**: El Global Interpreter Lock limita la ejecución paralela verdadera
    - **Modelos rápidos**: Los modelos predicen muy rápido, el overhead es significativo
    - **I/O vs CPU**: Threading es mejor para I/O-bound, estos modelos son CPU-bound
    
    **Para mejor paralelismo real**: Usar `multiprocessing` o implementar en C++/CUDA
    """)

# Sidebar info
with st.sidebar:
    st.markdown("---")
    st.markdown("### ℹ️ Información del Sistema")
    st.markdown(f"""
    - **Modelos activos**: {len(predictor.models)}
    - **Dataset**: Pima Indians Diabetes
    - **Threading**: ThreadPoolExecutor
    - **Framework**: Streamlit + Plotly
    """)
    
    if st.button("📚 Ver Documentación"):
        st.markdown("""
        ### Descripción de Variables
        
        - **Embarazos**: Número de veces embarazada
        - **Glucosa**: Concentración de glucosa en plasma (mg/dL)
        - **Presión**: Presión arterial diastólica (mm Hg)
        - **Grosor**: Pliegue cutáneo tricipital (mm)
        - **Insulina**: Insulina sérica en 2h (μU/mL)
        - **BMI**: Índice de masa corporal
        - **DPF**: Función de pedigrí de diabetes
        - **Edad**: Años
        """)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray;'>
    <p>🏥 Diabetes Prediction System v1.0 | Desarrollado con Streamlit + Plotly</p>
    <p>⚠️ Este sistema es solo para fines educativos. No reemplaza el diagnóstico médico profesional.</p>
</div>
""", unsafe_allow_html=True)