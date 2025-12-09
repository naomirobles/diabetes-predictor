import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import numpy as np

def create_gauge_chart(value, title="Riesgo de Diabetes"):
    """Crea un gauge chart bonito"""
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=value * 100,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': title, 'font': {'size': 24}},
        delta={'reference': 50, 'increasing': {'color': "red"}},
        gauge={
            'axis': {'range': [None, 100], 'tickwidth': 1}, # tickcolor removed for theme compatibility
            'bar': {'color': "#1f77b4"}, # Changed to Streamlit blue
            # 'bgcolor': "white", # Removed to support dark mode
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 30], 'color': '#90EE90'},
                {'range': [30, 70], 'color': '#FFD700'},
                {'range': [70, 100], 'color': '#FF6B6B'}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 70
            }
        }
    ))
    
    fig.update_layout(
        # paper_bgcolor="white",  # Removed to support dark mode
        # font={'color': "darkblue", 'family': "Arial"}, # Removed to support dark mode
        font={'family': "Arial"},
        height=400
    )
    
    return fig

def create_model_comparison_chart(predictions):
    """Gráfico de barras comparando modelos"""
    models = list(predictions.keys())
    values = [predictions[m] * 100 for m in models]
    
    # Colores personalizados
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    
    fig = go.Figure([go.Bar(
        x=models,
        y=values,
        marker_color=colors[:len(models)],
        text=[f'{v:.1f}%' for v in values],
        textposition='outside',
    )])
    
    fig.update_layout(
        title="Predicción por Modelo",
        yaxis_title="Probabilidad de Diabetes (%)",
        xaxis_title="Modelo",
        height=400,
        showlegend=False,
        # plot_bgcolor='white', # Removed for dark mode support
        # yaxis=dict(gridcolor='lightgray') # Removed for dark mode support
    )
    
    return fig

def create_feature_importance_chart(importances, input_values, feature_names):
    """Gráfico de importancia de features con valores actuales"""
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('Importancia de Variables', 'Valores Actuales del Paciente'),
        specs=[[{'type': 'bar'}, {'type': 'bar'}]]
    )
    
    # Importancia
    fig.add_trace(
        go.Bar(
            y=feature_names,
            x=list(importances.values()),
            orientation='h',
            marker_color='lightblue',
            name='Importancia'
        ),
        row=1, col=1
    )
    
    # Valores actuales
    normalized_values = (input_values - np.min(input_values)) / (np.max(input_values) - np.min(input_values))
    
    fig.add_trace(
        go.Bar(
            y=feature_names,
            x=normalized_values,
            orientation='h',
            marker_color='lightcoral',
            name='Valor'
        ),
        row=1, col=2
    )
    
    fig.update_layout(height=500, showlegend=False)
    
    return fig

def create_radar_chart(input_values, feature_names, avg_values):
    """Radar chart comparando paciente con promedio"""
    # Normalizar valores
    normalized_patient = (input_values - np.min(avg_values)) / (np.max(avg_values) - np.min(avg_values))
    normalized_avg = (avg_values - np.min(avg_values)) / (np.max(avg_values) - np.min(avg_values))
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatterpolar(
        r=normalized_patient,
        theta=feature_names,
        fill='toself',
        name='Paciente',
        line_color='red'
    ))
    
    fig.add_trace(go.Scatterpolar(
        r=normalized_avg,
        theta=feature_names,
        fill='toself',
        name='Promedio',
        line_color='#636EFA' # Changed from 'blue' to lighter blue for dark mode
    ))
    
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        showlegend=True,
        title="Comparación con Valores Promedio",
        height=500
    )
    
    return fig

def create_performance_comparison_chart(parallel_time, sequential_time, num_models):
    """Compara rendimiento paralelo vs secuencial"""
    speedup = sequential_time / parallel_time
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        x=['Secuencial', 'Paralelo'],
        y=[sequential_time * 1000, parallel_time * 1000],
        marker_color=['red', 'green'],
        text=[f'{sequential_time*1000:.2f}ms', f'{parallel_time*1000:.2f}ms'],
        textposition='outside'
    ))
    
    fig.update_layout(
        title=f"Comparación de Rendimiento (Speedup: {speedup:.2f}x)",
        yaxis_title="Tiempo (ms)",
        height=400
    )
    
    return fig