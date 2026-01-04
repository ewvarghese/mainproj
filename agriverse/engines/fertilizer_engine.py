"""
AgriVerse - Fertilizer Recommendation Engine (INM-Based)
Integrated Nutrient Management (INM) based recommendations.

Based on:
- ICAR fertilizer guidelines
- Soil test-based recommendations
- Organic + inorganic nutrient integration

Author: AgriVerse Team
Version: 1.0.0
"""

import os
import pandas as pd
from typing import Dict, List, Optional


class FertilizerEngine:
    """
    INM-based fertilizer recommendation engine.
    Provides balanced nutrient management suggestions.
    """
    
    FERTILIZER_NUTRIENTS = {
        'urea': {'n': 46, 'p': 0, 'k': 0},
        'dap': {'n': 18, 'p': 46, 'k': 0},
        'mop': {'n': 0, 'p': 0, 'k': 60},
        'ssp': {'n': 0, 'p': 16, 'k': 0},
        'npk_10_26_26': {'n': 10, 'p': 26, 'k': 26},
        'npk_12_32_16': {'n': 12, 'p': 32, 'k': 16},
        'npk_20_20_0': {'n': 20, 'p': 20, 'k': 0},
        'ammonium_sulphate': {'n': 21, 'p': 0, 'k': 0},
    }
    
    ORGANIC_NUTRIENTS = {
        'fym': {'n': 0.5, 'p': 0.2, 'k': 0.5, 'application_rate': 10000},
        'vermicompost': {'n': 1.5, 'p': 0.8, 'k': 1.0, 'application_rate': 5000},
        'poultry_manure': {'n': 3.0, 'p': 2.5, 'k': 1.5, 'application_rate': 2000},
        'green_manure': {'n': 0.5, 'p': 0.1, 'k': 0.4, 'application_rate': 8000},
        'neem_cake': {'n': 5.0, 'p': 1.0, 'k': 1.5, 'application_rate': 500},
    }
    
    BIOFERTILIZERS = {
        'rhizobium': {
            'crops': ['groundnut', 'soybean', 'chickpea', 'greengram', 'blackgram', 
                     'pigeonpea', 'lentil', 'cowpea'],
            'benefit': 'Fixes 50-100 kg N/ha through symbiotic nitrogen fixation',
            'application': 'Seed treatment @ 200g/10kg seed'
        },
        'azotobacter': {
            'crops': ['rice', 'wheat', 'maize', 'cotton', 'sugarcane', 'vegetables'],
            'benefit': 'Fixes 20-40 kg N/ha through non-symbiotic fixation',
            'application': 'Seed treatment @ 200g/10kg seed or soil application'
        },
        'azospirillum': {
            'crops': ['rice', 'maize', 'sorghum', 'pearl_millet', 'sugarcane'],
            'benefit': 'Fixes 20-40 kg N/ha, produces growth hormones',
            'application': 'Seed treatment @ 200g/10kg seed'
        },
        'psb': {
            'crops': ['all'],
            'benefit': 'Solubilizes fixed phosphorus, saves 25-30% P fertilizer',
            'application': 'Seed treatment @ 200g/10kg seed or soil application @ 5kg/ha'
        },
        'kdb': {
            'crops': ['all'],
            'benefit': 'Mobilizes potassium from soil minerals',
            'application': 'Soil application @ 5kg/ha'
        },
        'mycorrhiza': {
            'crops': ['vegetables', 'fruit_crops', 'plantation_crops'],
            'benefit': 'Enhances P uptake, improves drought tolerance',
            'application': 'Nursery treatment or soil application'
        }
    }
    
    def __init__(self, data_dir: str = None):
        """Initialize the fertilizer engine."""
        if data_dir is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            data_dir = os.path.join(base_dir, "data")
        
        self.data_dir = data_dir
        self.crops_df = None
        self._load_data()
    
    def _load_data(self) -> None:
        """Load crop nutrient requirement data."""
        try:
            crops_path = os.path.join(self.data_dir, "crops_core.csv")
            if os.path.exists(crops_path):
                self.crops_df = pd.read_csv(crops_path)
                print(f"[INFO] FertilizerEngine loaded crops data: {len(self.crops_df)} crops")
            else:
                print("[WARNING] crops_core.csv not found for FertilizerEngine")
                self._create_fallback()
        except Exception as e:
            print(f"[WARNING] Error loading crops data: {e}")
            self._create_fallback()
    
    def _create_fallback(self) -> None:
        """Create fallback crop data."""
        self.crops_df = pd.DataFrame({
            'crop': ['rice', 'wheat', 'maize', 'groundnut', 'cotton'],
            'category': ['cereal', 'cereal', 'cereal', 'legume', 'fiber'],
            'n_need': [120, 120, 150, 25, 150],
            'p_need': [60, 60, 75, 50, 60],
            'k_need': [40, 40, 40, 40, 60],
            'ph_min': [5.5, 6.0, 5.8, 6.0, 6.0],
            'ph_max': [7.0, 7.5, 7.0, 7.0, 8.0]
        })
    
    def get_crop_requirement(self, crop: str) -> Optional[Dict]:
        """Get NPK requirement for a crop."""
        crop = crop.lower().strip().replace(" ", "_")
        
        if self.crops_df is None:
            return None
        
        crop_row = self.crops_df[self.crops_df['crop'] == crop]
        
        if crop_row.empty:
            return None
        
        row = crop_row.iloc[0]
        return {
            'crop': crop,
            'n_need': float(row['n_need']),
            'p_need': float(row['p_need']),
            'k_need': float(row['k_need']),
            'category': row['category']
        }
    
    def calculate_fertilizer_dose(
        self,
        crop: str,
        soil_n: float = 0,
        soil_p: float = 0,
        soil_k: float = 0,
        organic_matter: float = 0,
        area_hectares: float = 1.0
    ) -> Dict:
        """
        Calculate fertilizer doses based on crop requirement and soil status.
        """
        result = {
            'crop': crop,
            'area_hectares': area_hectares,
            'nutrient_requirement': {},
            'fertilizer_schedule': [],
            'organic_recommendations': [],
            'biofertilizer_recommendations': [],
            'inm_package': {},
            'warnings': []
        }
        
        req = self.get_crop_requirement(crop)
        
        if req is None:
            result['warnings'].append(f"No data for {crop}, using general recommendations")
            req = {'n_need': 100, 'p_need': 50, 'k_need': 50, 'category': 'general'}
        
        efficiency = 0.5
        
        net_n = max(0, (req['n_need'] - soil_n) / efficiency)
        net_p = max(0, (req['p_need'] - soil_p) / efficiency)
        net_k = max(0, (req['k_need'] - soil_k) / efficiency)
        
        result['nutrient_requirement'] = {
            'crop_n_need': req['n_need'],
            'crop_p_need': req['p_need'],
            'crop_k_need': req['k_need'],
            'soil_n': soil_n,
            'soil_p': soil_p,
            'soil_k': soil_k,
            'net_n_required': round(net_n, 1),
            'net_p_required': round(net_p, 1),
            'net_k_required': round(net_k, 1)
        }
        
        inm_organic_fraction = 0.5 if organic_matter < 1.0 else 0.3
        
        fertilizer_schedule = self._calculate_fertilizer_quantities(
            net_n * (1 - inm_organic_fraction),
            net_p * (1 - inm_organic_fraction),
            net_k * (1 - inm_organic_fraction),
            area_hectares
        )
        result['fertilizer_schedule'] = fertilizer_schedule
        
        organic_recs = self._get_organic_recommendations(
            net_n * inm_organic_fraction,
            net_p * inm_organic_fraction,
            net_k * inm_organic_fraction,
            area_hectares
        )
        result['organic_recommendations'] = organic_recs
        
        biofert_recs = self._get_biofertilizer_recommendations(crop, req.get('category', ''))
        result['biofertilizer_recommendations'] = biofert_recs
        
        result['inm_package'] = {
            'approach': 'Integrated Nutrient Management',
            'organic_fraction': f"{int(inm_organic_fraction * 100)}%",
            'inorganic_fraction': f"{int((1 - inm_organic_fraction) * 100)}%",
            'key_principle': 'Combine organic manures, biofertilizers, and chemical fertilizers',
            'benefits': [
                'Improved soil health',
                'Reduced chemical input costs',
                'Sustainable nutrient supply',
                'Enhanced nutrient use efficiency'
            ]
        }
        
        return result
    
    def _calculate_fertilizer_quantities(
        self, 
        n_required: float, 
        p_required: float, 
        k_required: float,
        area: float
    ) -> List[Dict]:
        """Calculate specific fertilizer quantities."""
        schedule = []
        
        dap_for_p = (p_required / 46) * 100 * area
        n_from_dap = dap_for_p * 0.18
        
        remaining_n = n_required * area - n_from_dap
        urea_needed = max(0, (remaining_n / 46) * 100)
        
        mop_needed = (k_required / 60) * 100 * area
        
        schedule.append({
            'timing': 'Basal (at sowing)',
            'fertilizers': [
                {'name': 'DAP', 'quantity_kg': round(dap_for_p, 1), 'purpose': 'Phosphorus + partial Nitrogen'},
                {'name': 'MOP', 'quantity_kg': round(mop_needed * 0.5, 1), 'purpose': 'Potassium'},
                {'name': 'Urea', 'quantity_kg': round(urea_needed * 0.33, 1), 'purpose': 'Nitrogen (1st split)'}
            ]
        })
        
        schedule.append({
            'timing': 'First top dressing (3-4 weeks)',
            'fertilizers': [
                {'name': 'Urea', 'quantity_kg': round(urea_needed * 0.33, 1), 'purpose': 'Nitrogen (2nd split)'},
                {'name': 'MOP', 'quantity_kg': round(mop_needed * 0.25, 1), 'purpose': 'Potassium'}
            ]
        })
        
        schedule.append({
            'timing': 'Second top dressing (6-7 weeks)',
            'fertilizers': [
                {'name': 'Urea', 'quantity_kg': round(urea_needed * 0.34, 1), 'purpose': 'Nitrogen (3rd split)'},
                {'name': 'MOP', 'quantity_kg': round(mop_needed * 0.25, 1), 'purpose': 'Potassium'}
            ]
        })
        
        return schedule
    
    def _get_organic_recommendations(
        self, 
        n_required: float, 
        p_required: float, 
        k_required: float,
        area: float
    ) -> List[Dict]:
        """Get organic manure recommendations."""
        recommendations = []
        
        fym_rate = self.ORGANIC_NUTRIENTS['fym']['application_rate'] * area
        recommendations.append({
            'type': 'Farm Yard Manure (FYM)',
            'quantity_kg': fym_rate,
            'timing': '2-3 weeks before sowing',
            'application': 'Broadcast and incorporate',
            'nutrients_supplied': {
                'n_kg': round(fym_rate * 0.005, 1),
                'p_kg': round(fym_rate * 0.002, 1),
                'k_kg': round(fym_rate * 0.005, 1)
            }
        })
        
        vermi_rate = self.ORGANIC_NUTRIENTS['vermicompost']['application_rate'] * area
        recommendations.append({
            'type': 'Vermicompost',
            'quantity_kg': vermi_rate,
            'timing': 'At sowing',
            'application': 'Apply in furrows or mix with soil',
            'nutrients_supplied': {
                'n_kg': round(vermi_rate * 0.015, 1),
                'p_kg': round(vermi_rate * 0.008, 1),
                'k_kg': round(vermi_rate * 0.010, 1)
            }
        })
        
        neem_rate = self.ORGANIC_NUTRIENTS['neem_cake']['application_rate'] * area
        recommendations.append({
            'type': 'Neem Cake',
            'quantity_kg': neem_rate,
            'timing': 'At sowing (soil application)',
            'application': 'Mix with soil or apply in rows',
            'benefits': ['Nutrient supply', 'Pest deterrent', 'Nematicidal action']
        })
        
        return recommendations
    
    def _get_biofertilizer_recommendations(self, crop: str, category: str) -> List[Dict]:
        """Get biofertilizer recommendations based on crop."""
        crop = crop.lower()
        recommendations = []
        
        for biofert_name, biofert_info in self.BIOFERTILIZERS.items():
            applicable_crops = biofert_info['crops']
            
            if 'all' in applicable_crops or crop in applicable_crops or category in applicable_crops:
                recommendations.append({
                    'name': biofert_name.upper().replace('_', ' '),
                    'application': biofert_info['application'],
                    'benefit': biofert_info['benefit']
                })
        
        if not any(r['name'] == 'PSB' for r in recommendations):
            recommendations.append({
                'name': 'PSB (Phosphate Solubilizing Bacteria)',
                'application': 'Seed treatment @ 200g/10kg seed',
                'benefit': 'Solubilizes fixed phosphorus, saves 25-30% P fertilizer'
            })
        
        return recommendations
    
    def recommend(
        self,
        crop: str,
        n: float = 0,
        p: float = 0,
        k: float = 0,
        ph: float = 6.5,
        area: float = 1.0
    ) -> Dict:
        """
        Main recommendation method.
        """
        result = self.calculate_fertilizer_dose(
            crop=crop,
            soil_n=n,
            soil_p=p,
            soil_k=k,
            area_hectares=area
        )
        
        if ph < 5.5:
            result['warnings'].append("Soil is acidic. Consider lime application.")
            result['soil_amendments'] = [{
                'amendment': 'Agricultural Lime',
                'rate': '2-4 tonnes/ha',
                'purpose': 'Raise soil pH'
            }]
        elif ph > 8.0:
            result['warnings'].append("Soil is alkaline. Consider gypsum application.")
            result['soil_amendments'] = [{
                'amendment': 'Gypsum',
                'rate': '2-5 tonnes/ha',
                'purpose': 'Ameliorate sodicity'
            }]
        
        result['source'] = 'inm_rule_based_engine'
        
        return result


if __name__ == "__main__":
    print("=" * 60)
    print("Testing FertilizerEngine")
    print("=" * 60)
    
    engine = FertilizerEngine()
    
    print("\n--- Fertilizer Recommendation for RICE ---")
    rec = engine.recommend(crop='rice', n=30, p=15, k=20, ph=6.5, area=1.0)
    
    print(f"Crop: {rec['crop']}")
    print(f"Net N Required: {rec['nutrient_requirement']['net_n_required']} kg/ha")
    print(f"Net P Required: {rec['nutrient_requirement']['net_p_required']} kg/ha")
    print(f"Net K Required: {rec['nutrient_requirement']['net_k_required']} kg/ha")
    
    print("\nFertilizer Schedule:")
    for stage in rec['fertilizer_schedule']:
        print(f"  {stage['timing']}:")
        for fert in stage['fertilizers']:
            print(f"    - {fert['name']}: {fert['quantity_kg']} kg")
