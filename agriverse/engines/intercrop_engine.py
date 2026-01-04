"""
AgriVerse - Intercrop Recommendation Engine (Rule-Based)
Based on ICAR, TNAU, and traditional Indian farming practices.

This engine provides companion crop recommendations using:
1. CSV-based compatibility lookup
2. Agronomic rules for complementary nutrient needs
3. Growth pattern compatibility

Author: AgriVerse Team
Version: 1.0.0
"""

import os
import pandas as pd
from typing import Dict, List, Optional


class IntercropEngine:
    """
    Rule-based intercropping recommendation engine.
    Provides fallback functionality when ML model is unavailable.
    """
    
    def __init__(self, data_dir: str = None):
        """
        Initialize the intercrop engine with data directory.
        
        Args:
            data_dir: Path to the data directory containing CSV files
        """
        if data_dir is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            data_dir = os.path.join(base_dir, "data")
        
        self.data_dir = data_dir
        self.crops_df = None
        self.companions_df = None
        self.environment_df = None
        self._load_data()
    
    def _load_data(self) -> None:
        """Load CSV data files with error handling."""
        try:
            crops_path = os.path.join(self.data_dir, "crops_core.csv")
            if os.path.exists(crops_path):
                self.crops_df = pd.read_csv(crops_path)
                print(f"[INFO] Loaded crops_core.csv: {len(self.crops_df)} crops")
            else:
                print(f"[WARNING] crops_core.csv not found at {crops_path}")
                self._create_fallback_crops()
        except Exception as e:
            print(f"[WARNING] Error loading crops_core.csv: {e}")
            self._create_fallback_crops()
        
        try:
            companions_path = os.path.join(self.data_dir, "companion_plants.csv")
            if os.path.exists(companions_path):
                self.companions_df = pd.read_csv(companions_path)
                print(f"[INFO] Loaded companion_plants.csv: {len(self.companions_df)} entries")
            else:
                print(f"[WARNING] companion_plants.csv not found")
                self._create_fallback_companions()
        except Exception as e:
            print(f"[WARNING] Error loading companion_plants.csv: {e}")
            self._create_fallback_companions()
        
        try:
            env_path = os.path.join(self.data_dir, "crop_environment.csv")
            if os.path.exists(env_path):
                self.environment_df = pd.read_csv(env_path)
                print(f"[INFO] Loaded crop_environment.csv: {len(self.environment_df)} entries")
            else:
                print(f"[WARNING] crop_environment.csv not found")
                self._create_fallback_environment()
        except Exception as e:
            print(f"[WARNING] Error loading crop_environment.csv: {e}")
            self._create_fallback_environment()
    
    def _create_fallback_crops(self) -> None:
        """Create minimal fallback crop data."""
        self.crops_df = pd.DataFrame({
            'crop': ['rice', 'wheat', 'maize', 'groundnut', 'soybean', 'cotton', 'sugarcane'],
            'category': ['cereal', 'cereal', 'cereal', 'legume', 'legume', 'fiber', 'cash'],
            'n_need': [120, 120, 150, 25, 30, 150, 250],
            'p_need': [60, 60, 75, 50, 60, 60, 100],
            'k_need': [40, 40, 40, 40, 40, 60, 120],
            'ph_min': [5.5, 6.0, 5.8, 6.0, 6.0, 6.0, 6.0],
            'ph_max': [7.0, 7.5, 7.0, 7.0, 7.0, 8.0, 8.0]
        })
        print("[INFO] Using fallback crop data")
    
    def _create_fallback_companions(self) -> None:
        """Create minimal fallback companion data."""
        self.companions_df = pd.DataFrame({
            'main_crop': ['rice', 'wheat', 'maize', 'groundnut', 'cotton', 'sugarcane'],
            'good_intercrop': ['greengram|blackgram', 'chickpea|lentil', 
                              'soybean|groundnut', 'maize|sorghum', 
                              'groundnut|greengram', 'potato|greengram'],
            'avoid_crop': ['wheat', 'rice', 'sorghum', 'onion', 'none', 'none']
        })
        print("[INFO] Using fallback companion data")
    
    def _create_fallback_environment(self) -> None:
        """Create minimal fallback environment data."""
        self.environment_df = pd.DataFrame({
            'crop': ['rice', 'wheat', 'maize', 'groundnut', 'soybean', 'cotton', 'sugarcane'],
            'temp_min': [20, 10, 18, 25, 20, 21, 20],
            'temp_max': [35, 25, 32, 35, 30, 35, 35],
            'rain_min': [1000, 400, 600, 500, 600, 700, 1500],
            'rain_max': [2000, 700, 1200, 1000, 1000, 1200, 2500],
            'humidity': [80, 50, 65, 60, 65, 50, 75]
        })
        print("[INFO] Using fallback environment data")
    
    def get_crop_info(self, crop_name: str) -> Optional[Dict]:
        """
        Get detailed information about a specific crop.
        
        Args:
            crop_name: Name of the crop
            
        Returns:
            Dictionary with crop information or None if not found
        """
        crop_name = crop_name.lower().strip().replace(" ", "_")
        
        if self.crops_df is None:
            return None
        
        crop_row = self.crops_df[self.crops_df['crop'] == crop_name]
        
        if crop_row.empty:
            return None
        
        return crop_row.iloc[0].to_dict()
    
    def get_companions(self, main_crop: str) -> Dict[str, List[str]]:
        """
        Get companion crop recommendations from CSV data.
        
        Args:
            main_crop: Name of the main crop
            
        Returns:
            Dictionary with 'good' and 'avoid' crop lists
        """
        main_crop = main_crop.lower().strip().replace(" ", "_")
        
        result = {
            'good': [],
            'avoid': [],
            'source': 'rule_based'
        }
        
        if self.companions_df is None:
            return result
        
        companion_row = self.companions_df[self.companions_df['main_crop'] == main_crop]
        
        if companion_row.empty:
            return self._find_by_category(main_crop)
        
        row = companion_row.iloc[0]
        
        good_str = str(row.get('good_intercrop', ''))
        if good_str and good_str != 'nan':
            result['good'] = [c.strip() for c in good_str.split('|') if c.strip()]
        
        avoid_str = str(row.get('avoid_crop', ''))
        if avoid_str and avoid_str != 'nan' and avoid_str.lower() != 'none':
            result['avoid'] = [c.strip() for c in avoid_str.split('|') if c.strip()]
        
        return result
    
    def _find_by_category(self, main_crop: str) -> Dict[str, List[str]]:
        """
        Find compatible crops based on category rules.
        """
        result = {
            'good': [],
            'avoid': [],
            'source': 'category_rule'
        }
        
        if self.crops_df is None:
            return result
        
        crop_info = self.get_crop_info(main_crop)
        
        if crop_info is None:
            legumes = self.crops_df[self.crops_df['category'] == 'legume']['crop'].tolist()
            result['good'] = legumes[:3] if legumes else ['greengram', 'blackgram']
            return result
        
        category = crop_info.get('category', '')
        
        if category == 'cereal':
            legumes = self.crops_df[self.crops_df['category'] == 'legume']['crop'].tolist()
            result['good'] = legumes[:4]
            result['avoid'] = self.crops_df[
                (self.crops_df['category'] == 'cereal') & 
                (self.crops_df['crop'] != main_crop)
            ]['crop'].tolist()[:2]
        
        elif category == 'legume':
            cereals = self.crops_df[self.crops_df['category'] == 'cereal']['crop'].tolist()
            result['good'] = cereals[:3]
        
        elif category == 'vegetable':
            vegetables = self.crops_df[
                (self.crops_df['category'] == 'vegetable') & 
                (self.crops_df['crop'] != main_crop)
            ]['crop'].tolist()
            result['good'] = vegetables[:3]
        
        else:
            legumes = self.crops_df[self.crops_df['category'] == 'legume']['crop'].tolist()
            result['good'] = legumes[:3]
        
        return result
    
    def check_environment_compatibility(
        self, 
        crop: str, 
        temperature: float, 
        rainfall: float, 
        humidity: float
    ) -> Dict:
        """
        Check if environmental conditions are suitable for a crop.
        """
        crop = crop.lower().strip().replace(" ", "_")
        
        result = {
            'suitable': False,
            'warnings': [],
            'crop': crop
        }
        
        if self.environment_df is None:
            result['warnings'].append("Environment data unavailable")
            result['suitable'] = True
            return result
        
        env_row = self.environment_df[self.environment_df['crop'] == crop]
        
        if env_row.empty:
            result['warnings'].append(f"No environment data for {crop}")
            result['suitable'] = True
            return result
        
        env = env_row.iloc[0]
        warnings = []
        
        if temperature < env['temp_min']:
            warnings.append(f"Temperature too low (min: {env['temp_min']}°C)")
        elif temperature > env['temp_max']:
            warnings.append(f"Temperature too high (max: {env['temp_max']}°C)")
        
        if rainfall < env['rain_min']:
            warnings.append(f"Rainfall insufficient (min: {env['rain_min']}mm)")
        elif rainfall > env['rain_max']:
            warnings.append(f"Rainfall excessive (max: {env['rain_max']}mm)")
        
        expected_humidity = env['humidity']
        if abs(humidity - expected_humidity) > 25:
            warnings.append(f"Humidity suboptimal (ideal: {expected_humidity}%)")
        
        result['warnings'] = warnings
        result['suitable'] = len(warnings) == 0
        result['environment_data'] = env.to_dict()
        
        return result
    
    def recommend(
        self,
        main_crop: str,
        n: float = None,
        p: float = None,
        k: float = None,
        ph: float = None,
        temperature: float = None,
        rainfall: float = None,
        humidity: float = None
    ) -> Dict:
        """
        Generate comprehensive intercrop recommendation.
        """
        main_crop = main_crop.lower().strip().replace(" ", "_")
        
        result = {
            'main_crop': main_crop,
            'recommended_intercrops': [],
            'avoid_crops': [],
            'reasoning': [],
            'warnings': [],
            'source': 'rule_based_engine'
        }
        
        companions = self.get_companions(main_crop)
        result['recommended_intercrops'] = companions['good']
        result['avoid_crops'] = companions['avoid']
        
        crop_info = self.get_crop_info(main_crop)
        if crop_info:
            result['main_crop_info'] = crop_info
            result['reasoning'].append(f"{main_crop} is a {crop_info.get('category', 'crop')}")
        
        if ph is not None and crop_info:
            ph_min = crop_info.get('ph_min', 5.5)
            ph_max = crop_info.get('ph_max', 7.5)
            if ph < ph_min or ph > ph_max:
                result['warnings'].append(
                    f"Soil pH {ph} outside optimal range ({ph_min}-{ph_max})"
                )
        
        if temperature is not None and rainfall is not None and humidity is not None:
            suitable_intercrops = []
            for intercrop in result['recommended_intercrops']:
                env_check = self.check_environment_compatibility(
                    intercrop, temperature, rainfall, humidity
                )
                if env_check['suitable']:
                    suitable_intercrops.append(intercrop)
                else:
                    result['reasoning'].append(
                        f"{intercrop} may have issues: {', '.join(env_check['warnings'])}"
                    )
            
            if suitable_intercrops:
                result['recommended_intercrops'] = suitable_intercrops
        
        if crop_info and crop_info.get('category') == 'cereal':
            result['reasoning'].append(
                "Legumes recommended for nitrogen fixation and soil health"
            )
        elif crop_info and crop_info.get('category') == 'legume':
            result['reasoning'].append(
                "Cereals provide structural support and utilize fixed nitrogen"
            )
        
        if not result['recommended_intercrops']:
            result['recommended_intercrops'] = ['greengram', 'blackgram', 'cowpea']
            result['reasoning'].append("Default legume recommendations for soil health")
        
        return result
    
    def get_all_crops(self) -> List[str]:
        """Get list of all available crops."""
        if self.crops_df is not None:
            return self.crops_df['crop'].tolist()
        return []


if __name__ == "__main__":
    print("=" * 60)
    print("Testing IntercropEngine")
    print("=" * 60)
    
    engine = IntercropEngine()
    
    test_crops = ['rice', 'wheat', 'cotton', 'maize']
    
    for crop in test_crops:
        print(f"\n--- Recommendations for {crop.upper()} ---")
        rec = engine.recommend(
            main_crop=crop,
            ph=6.5,
            temperature=28,
            rainfall=800,
            humidity=65
        )
        print(f"Recommended: {', '.join(rec['recommended_intercrops'])}")
        print(f"Avoid: {', '.join(rec['avoid_crops'])}")
        print(f"Reasoning: {rec['reasoning']}")
