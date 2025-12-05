import joblib
import numpy as np
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import time

class ParallelPredictor:
    def __init__(self, models_dir='models/saved_models'):
        """Carga todos los modelos entrenados"""
        self.models = {}
        self.scaler = joblib.load(f'{models_dir}/scaler.pkl')
        
        model_names = [
            'random_forest',
            'xgboost', 
            'svm',
            'logistic_regression',
            'neural_network',
            'gradient_boosting'
        ]
        
        for name in model_names:
            try:
                self.models[name] = joblib.load(f'{models_dir}/{name}.pkl')
            except:
                print(f"⚠️ No se pudo cargar {name}")
    
    def predict_single_model(self, model_name, model, X):
        """Predice con un solo modelo (ejecuta en thread separado)"""
        start_time = time.time()
        
        try:
            probability = model.predict_proba(X)[0][1]
            prediction = model.predict(X)[0]
        except:
            probability = 0.5
            prediction = 0
        
        duration = time.time() - start_time
        
        return {
            'model': model_name,
            'probability': float(probability),
            'prediction': int(prediction),
            'duration': duration
        }
    
    def predict_parallel(self, input_data):
        """Ejecuta predicciones en paralelo usando ThreadPoolExecutor"""
        # Preprocesar input
        X = self.scaler.transform(input_data)
        
        results = {}
        durations = {}
        
        # Usar ThreadPoolExecutor para paralelismo real
        with ThreadPoolExecutor(max_workers=len(self.models)) as executor:
            # Enviar todas las tareas
            future_to_model = {
                executor.submit(self.predict_single_model, name, model, X): name
                for name, model in self.models.items()
            }
            
            # Recolectar resultados conforme terminan
            for future in as_completed(future_to_model):
                result = future.result()
                model_name = result['model']
                results[model_name] = result['probability']
                durations[model_name] = result['duration']
        
        # Calcular ensemble (promedio ponderado)
        ensemble_prob = np.mean(list(results.values()))
        
        # Calcular confianza basada en desviación estándar
        confidence = 1 - np.std(list(results.values()))
        
        return {
            'individual_predictions': results,
            'ensemble_prediction': float(ensemble_prob),
            'ensemble_class': int(ensemble_prob >= 0.5),
            'confidence': float(confidence),
            'durations': durations,
            'total_time': sum(durations.values())
        }
    
    def predict_sequential(self, input_data):
        """Predicción secuencial (para comparación)"""
        X = self.scaler.transform(input_data)
        
        start_time = time.time()
        results = {}
        
        for name, model in self.models.items():
            prob = model.predict_proba(X)[0][1]
            results[name] = float(prob)
        
        total_time = time.time() - start_time
        ensemble_prob = np.mean(list(results.values()))
        
        return {
            'individual_predictions': results,
            'ensemble_prediction': float(ensemble_prob),
            'total_time': total_time
        }
    
    def get_feature_importance(self, feature_names):
        """Obtiene importancia de features del Random Forest"""
        if 'random_forest' in self.models:
            importances = self.models['random_forest'].feature_importances_
            return dict(zip(feature_names, importances))
        return None