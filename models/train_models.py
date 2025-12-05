import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
import xgboost as xgb
from imblearn.over_sampling import SMOTE
import joblib
import warnings
warnings.filterwarnings('ignore')

class DiabetesModelTrainer:
    def __init__(self, data_path='data/diabetes.csv'):
        self.data_path = data_path
        self.models = {}
        self.scaler = StandardScaler()
        
    def load_and_preprocess_data(self):
        """Carga y preprocesa el dataset"""
        print("Cargando dataset...")
        df = pd.read_csv(self.data_path)
        
        # Features y target
        X = df.drop('Outcome', axis=1)
        y = df['Outcome']
        
        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Normalización
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Aplicar SMOTE para balancear clases
        smote = SMOTE(random_state=42)
        X_train_balanced, y_train_balanced = smote.fit_resample(X_train_scaled, y_train)
        
        print(f"✅ Datos cargados: {X_train_balanced.shape[0]} muestras de entrenamiento")
        
        return X_train_balanced, X_test_scaled, y_train_balanced, y_test
    
    def train_random_forest(self, X_train, y_train):
        """Entrena Random Forest con Grid Search"""
        print("\n🌲 Entrenando Random Forest...")
        
        param_grid = {
            'n_estimators': [100, 200],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5]
        }
        
        rf = RandomForestClassifier(random_state=42)
        grid_search = GridSearchCV(rf, param_grid, cv=5, n_jobs=-1, verbose=1)
        grid_search.fit(X_train, y_train)
        
        print(f"✅ Mejores parámetros: {grid_search.best_params_}")
        return grid_search.best_estimator_
    
    def train_xgboost(self, X_train, y_train):
        """Entrena XGBoost"""
        print("\n⚡ Entrenando XGBoost...")
        
        model = xgb.XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42
        )
        model.fit(X_train, y_train)
        
        print("✅ XGBoost entrenado")
        return model
    
    def train_svm(self, X_train, y_train):
        """Entrena SVM"""
        print("\n🔷 Entrenando SVM...")
        
        model = SVC(
            kernel='rbf',
            C=1.0,
            gamma='scale',
            probability=True,
            random_state=42
        )
        model.fit(X_train, y_train)
        
        print("✅ SVM entrenado")
        return model
    
    def train_logistic_regression(self, X_train, y_train):
        """Entrena Regresión Logística"""
        print("\n📈 Entrenando Logistic Regression...")
        
        model = LogisticRegression(
            max_iter=1000,
            random_state=42,
            C=0.1
        )
        model.fit(X_train, y_train)
        
        print("✅ Logistic Regression entrenado")
        return model
    
    def train_neural_network(self, X_train, y_train):
        """Entrena Red Neuronal"""
        print("\n🧠 Entrenando Neural Network...")
        
        model = MLPClassifier(
            hidden_layer_sizes=(100, 50),
            activation='relu',
            max_iter=500,
            random_state=42,
            early_stopping=True
        )
        model.fit(X_train, y_train)
        
        print("✅ Neural Network entrenado")
        return model
    
    def train_gradient_boosting(self, X_train, y_train):
        """Entrena Gradient Boosting"""
        print("\n📊 Entrenando Gradient Boosting...")
        
        model = GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            random_state=42
        )
        model.fit(X_train, y_train)
        
        print("✅ Gradient Boosting entrenado")
        return model
    
    def evaluate_models(self, X_test, y_test):
        """Evalúa todos los modelos"""
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
        
        print("\n📊 Evaluación de Modelos:")
        print("-" * 80)
        
        results = {}
        for name, model in self.models.items():
            y_pred = model.predict(X_test)
            y_proba = model.predict_proba(X_test)[:, 1]
            
            results[name] = {
                'accuracy': accuracy_score(y_test, y_pred),
                'precision': precision_score(y_test, y_pred),
                'recall': recall_score(y_test, y_pred),
                'f1': f1_score(y_test, y_pred),
                'roc_auc': roc_auc_score(y_test, y_proba)
            }
            
            print(f"\n{name}:")
            print(f"  Accuracy:  {results[name]['accuracy']:.4f}")
            print(f"  Precision: {results[name]['precision']:.4f}")
            print(f"  Recall:    {results[name]['recall']:.4f}")
            print(f"  F1-Score:  {results[name]['f1']:.4f}")
            print(f"  ROC-AUC:   {results[name]['roc_auc']:.4f}")
        
        return results
    
    def save_models(self):
        """Guarda todos los modelos y el scaler"""
        print("\n💾 Guardando modelos...")
        
        import os
        os.makedirs('models/saved_models', exist_ok=True)
        
        # Guardar cada modelo
        for name, model in self.models.items():
            filename = f"models/saved_models/{name.lower().replace(' ', '_')}.pkl"
            joblib.dump(model, filename)
            print(f"  ✅ {name} guardado")
        
        # Guardar scaler
        joblib.dump(self.scaler, 'models/saved_models/scaler.pkl')
        print("  ✅ Scaler guardado")
        
        print("\n🎉 Todos los modelos guardados exitosamente!")
    
    def train_all(self):
        """Entrena todos los modelos"""
        X_train, X_test, y_train, y_test = self.load_and_preprocess_data()
        
        # Entrenar cada modelo
        self.models['Random Forest'] = self.train_random_forest(X_train, y_train)
        self.models['XGBoost'] = self.train_xgboost(X_train, y_train)
        self.models['SVM'] = self.train_svm(X_train, y_train)
        self.models['Logistic Regression'] = self.train_logistic_regression(X_train, y_train)
        self.models['Neural Network'] = self.train_neural_network(X_train, y_train)
        self.models['Gradient Boosting'] = self.train_gradient_boosting(X_train, y_train)
        
        # Evaluar
        results = self.evaluate_models(X_test, y_test)
        
        # Guardar
        self.save_models()
        
        return results

# Script principal
if __name__ == "__main__":
    trainer = DiabetesModelTrainer()
    results = trainer.train_all()