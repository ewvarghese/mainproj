"""
AgriVerse - Machine Learning Engine
Optional ML-based intercrop prediction with safe fallback.

Author: AgriVerse Team
Version: 1.0.0
"""

import os
import warnings
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple

warnings.filterwarnings('ignore', category=UserWarning)

try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import LabelEncoder
    from sklearn.model_selection import train_test_split
    import joblib
    ML_AVAILABLE = True
except ImportError:
    ML_AVAILABLE = False
    print("[WARNING] scikit-learn not installed. ML features disabled.")


class MLEngine:
    """
    Machine Learning engine for intercrop prediction.
    """
    
    def __init__(self, data_dir: str = None, models_dir: str = None):
        if data_dir is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            data_dir = os.path.join(base_dir, "data")
        
        if models_dir is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            models_dir = os.path.join(base_dir, "models")
        
        self.data_dir = data_dir
        self.models_dir = models_dir
        self.model = None
        self.crop_encoder = None
        self.intercrop_encoder = None
        self.is_trained = False
        self.feature_columns = ['n', 'p', 'k', 'ph', 'temperature', 'rainfall', 'humidity', 'main_crop_encoded']
        
        os.makedirs(self.models_dir, exist_ok=True)
        self._load_model()
    
    def _load_model(self) -> bool:
        if not ML_AVAILABLE:
            return False
        
        model_path = os.path.join(self.models_dir, "intercrop_model.pkl")
        encoder_path = os.path.join(self.models_dir, "encoders.pkl")
        
        try:
            if os.path.exists(model_path) and os.path.exists(encoder_path):
                self.model = joblib.load(model_path)
                encoders = joblib.load(encoder_path)
                self.crop_encoder = encoders['crop_encoder']
                self.intercrop_encoder = encoders['intercrop_encoder']
                self.is_trained = True
                print("[INFO] ML model loaded successfully")
                return True
            else:
                print("[INFO] No pre-trained model found. Training will be needed.")
                return False
        except Exception as e:
            print(f"[WARNING] Error loading ML model: {e}")
            return False
    
    def _prepare_training_data(self) -> Optional[Tuple[pd.DataFrame, pd.Series]]:
        try:
            crops_path = os.path.join(self.data_dir, "crops_core.csv")
            companions_path = os.path.join(self.data_dir, "companion_plants.csv")
            environment_path = os.path.join(self.data_dir, "crop_environment.csv")
            
            if not all(os.path.exists(p) for p in [crops_path, companions_path, environment_path]):
                print("[WARNING] Required CSV files not found for ML training")
                return None
            
            crops_df = pd.read_csv(crops_path)
            companions_df = pd.read_csv(companions_path)
            environment_df = pd.read_csv(environment_path)
            
            merged = crops_df.merge(environment_df, on='crop', how='inner')
            merged = merged.merge(companions_df, left_on='crop', right_on='main_crop', how='inner')
            
            training_samples = []
            
            for _, row in merged.iterrows():
                good_intercrops = str(row['good_intercrop']).split('|')
                
                for intercrop in good_intercrops:
                    intercrop = intercrop.strip()
                    if intercrop and intercrop != 'nan':
                        for _ in range(3):
                            sample = {
                                'main_crop': row['crop'],
                                'n': row['n_need'] + np.random.uniform(-10, 10),
                                'p': row['p_need'] + np.random.uniform(-5, 5),
                                'k': row['k_need'] + np.random.uniform(-5, 5),
                                'ph': (row['ph_min'] + row['ph_max']) / 2 + np.random.uniform(-0.3, 0.3),
                                'temperature': (row['temp_min'] + row['temp_max']) / 2 + np.random.uniform(-2, 2),
                                'rainfall': (row['rain_min'] + row['rain_max']) / 2 + np.random.uniform(-100, 100),
                                'humidity': row['humidity'] + np.random.uniform(-5, 5),
                                'recommended_intercrop': intercrop
                            }
                            training_samples.append(sample)
            
            if not training_samples:
                print("[WARNING] No training samples generated")
                return None
            
            training_df = pd.DataFrame(training_samples)
            
            self.crop_encoder = LabelEncoder()
            self.intercrop_encoder = LabelEncoder()
            
            training_df['main_crop_encoded'] = self.crop_encoder.fit_transform(training_df['main_crop'])
            training_df['intercrop_encoded'] = self.intercrop_encoder.fit_transform(training_df['recommended_intercrop'])
            
            X = training_df[['n', 'p', 'k', 'ph', 'temperature', 'rainfall', 'humidity', 'main_crop_encoded']]
            y = training_df['intercrop_encoded']
            
            print(f"[INFO] Prepared {len(X)} training samples with {len(self.intercrop_encoder.classes_)} intercrop classes")
            
            return X, y
            
        except Exception as e:
            print(f"[WARNING] Error preparing training data: {e}")
            return None
    
    def train(self, force_retrain: bool = False) -> bool:
        if not ML_AVAILABLE:
            print("[WARNING] ML libraries not available")
            return False
        
        if self.is_trained and not force_retrain:
            print("[INFO] Model already trained. Use force_retrain=True to retrain.")
            return True
        
        print("[INFO] Starting ML model training...")
        
        data = self._prepare_training_data()
        if data is None:
            return False
        
        X, y = data
        
        try:
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            
            self.model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
            self.model.fit(X_train, y_train)
            
            train_score = self.model.score(X_train, y_train)
            test_score = self.model.score(X_test, y_test)
            
            print(f"[INFO] Training accuracy: {train_score:.2%}")
            print(f"[INFO] Testing accuracy: {test_score:.2%}")
            
            self._save_model()
            self.is_trained = True
            return True
            
        except Exception as e:
            print(f"[ERROR] Training failed: {e}")
            return False
    
    def _save_model(self) -> None:
        try:
            model_path = os.path.join(self.models_dir, "intercrop_model.pkl")
            encoder_path = os.path.join(self.models_dir, "encoders.pkl")
            
            joblib.dump(self.model, model_path)
            joblib.dump({
                'crop_encoder': self.crop_encoder,
                'intercrop_encoder': self.intercrop_encoder
            }, encoder_path)
            
            print(f"[INFO] Model saved to {model_path}")
            
        except Exception as e:
            print(f"[WARNING] Error saving model: {e}")
    
    def predict(
        self,
        main_crop: str,
        n: float,
        p: float,
        k: float,
        ph: float,
        temperature: float,
        rainfall: float,
        humidity: float,
        top_k: int = 3
    ) -> Dict:
        result = {
            'main_crop': main_crop,
            'predictions': [],
            'source': 'ml_engine',
            'model_status': 'unavailable'
        }
        
        if not ML_AVAILABLE:
            result['error'] = "ML libraries not available"
            return result
        
        if not self.is_trained:
            if not self.train():
                result['error'] = "Model not trained and training failed"
                return result
        
        try:
            main_crop_lower = main_crop.lower().strip().replace(" ", "_")
            
            if main_crop_lower not in self.crop_encoder.classes_:
                result['error'] = f"Unknown crop: {main_crop}"
                result['known_crops'] = list(self.crop_encoder.classes_)
                return result
            
            main_crop_encoded = self.crop_encoder.transform([main_crop_lower])[0]
            features = np.array([[n, p, k, ph, temperature, rainfall, humidity, main_crop_encoded]])
            probabilities = self.model.predict_proba(features)[0]
            top_indices = np.argsort(probabilities)[-top_k:][::-1]
            
            predictions = []
            for idx in top_indices:
                intercrop = self.intercrop_encoder.inverse_transform([idx])[0]
                confidence = probabilities[idx]
                predictions.append({
                    'intercrop': intercrop,
                    'confidence': round(float(confidence), 3)
                })
            
            result['predictions'] = predictions
            result['model_status'] = 'active'
            
            return result
            
        except Exception as e:
            result['error'] = str(e)
            return result
    
    def get_feature_importance(self) -> Optional[Dict]:
        if not self.is_trained or self.model is None:
            return None
        
        try:
            importances = self.model.feature_importances_
            feature_names = ['n', 'p', 'k', 'ph', 'temperature', 'rainfall', 'humidity', 'main_crop']
            
            importance_dict = {
                name: round(float(imp), 4) 
                for name, imp in zip(feature_names, importances)
            }
            
            return dict(sorted(importance_dict.items(), key=lambda x: x[1], reverse=True))
            
        except Exception as e:
            print(f"[WARNING] Error getting feature importance: {e}")
            return None


if __name__ == "__main__":
    print("=" * 60)
    print("Testing MLEngine")
    print("=" * 60)
    
    engine = MLEngine()
    
    print("\n--- Training ML Model ---")
    success = engine.train(force_retrain=True)
    
    if success:
        print("\n--- Testing Prediction for RICE ---")
        result = engine.predict(
            main_crop='rice', n=120, p=60, k=40, ph=6.5,
            temperature=28, rainfall=1200, humidity=75, top_k=5
        )
        
        print(f"Status: {result['model_status']}")
        print("Predictions:")
        for pred in result['predictions']:
            print(f"  - {pred['intercrop']}: {pred['confidence']:.1%}")
