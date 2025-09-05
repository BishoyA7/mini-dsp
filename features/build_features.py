"""
Feature engineering pipeline for RTB bidding system.
Handles OpenRTB 2.6 bid request data transformation into ML features.
"""

import pandas as pd
import polars as pl
import numpy as np
import hashlib
from typing import Dict, List, Optional, Tuple
import logging
from datetime import datetime, timedelta
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeatureBuilder:
    """
    Feature engineering pipeline for RTB bid requests.
    Converts OpenRTB bid requests into ML-ready features.
    """
    
    def __init__(self, feature_config: Dict = None):
        self.feature_config = feature_config or self._default_config()
        self.categorical_encoders = {}
        self.numerical_scalers = {}
        
    def _default_config(self) -> Dict:
        """Default feature engineering configuration"""
        return {
            'hash_space_size': 2**20,  # 1M buckets for hashing
            'max_categorical_values': 10000,
            'time_buckets': {
                'hour': 24,
                'day_of_week': 7,
                'day_of_month': 31
            },
            'geo_precision': 2,  # lat/lon precision
            'recency_windows': [1, 6, 24, 168],  # hours
            'frequency_windows': [24, 168, 720],  # hours
        }
    
    def hash_categorical(self, value: str, namespace: str = "") -> int:
        """Hash categorical values to fixed-size space"""
        combined = f"{namespace}:{value}"
        return int(hashlib.md5(combined.encode()).hexdigest(), 16) % self.feature_config['hash_space_size']
    
    def extract_openrtb_features(self, bid_request: Dict) -> Dict:
        """
        Extract features from OpenRTB 2.6 bid request.
        
        Args:
            bid_request: OpenRTB bid request JSON
            
        Returns:
            Dictionary of extracted features
        """
        features = {}
        
        # Time features
        timestamp = datetime.now()
        features.update(self._extract_time_features(timestamp))
        
        # Device features
        if 'device' in bid_request:
            features.update(self._extract_device_features(bid_request['device']))
        
        # Geo features
        if 'device' in bid_request and 'geo' in bid_request['device']:
            features.update(self._extract_geo_features(bid_request['device']['geo']))
        
        # App/Site features
        if 'app' in bid_request:
            features.update(self._extract_app_features(bid_request['app']))
        elif 'site' in bid_request:
            features.update(self._extract_site_features(bid_request['site']))
        
        # Impression features
        if 'imp' in bid_request and bid_request['imp']:
            features.update(self._extract_impression_features(bid_request['imp'][0]))
        
        # User features
        if 'user' in bid_request:
            features.update(self._extract_user_features(bid_request['user']))
        
        return features
    
    def _extract_time_features(self, timestamp: datetime) -> Dict:
        """Extract time-based features"""
        return {
            'hour_of_day': timestamp.hour,
            'day_of_week': timestamp.weekday(),
            'day_of_month': timestamp.day,
            'is_weekend': 1 if timestamp.weekday() >= 5 else 0,
            'hour_sin': np.sin(2 * np.pi * timestamp.hour / 24),
            'hour_cos': np.cos(2 * np.pi * timestamp.hour / 24),
            'dow_sin': np.sin(2 * np.pi * timestamp.weekday() / 7),
            'dow_cos': np.cos(2 * np.pi * timestamp.weekday() / 7),
        }
    
    def _extract_device_features(self, device: Dict) -> Dict:
        """Extract device-related features"""
        features = {}
        
        # Device type and OS
        features['device_type'] = self.hash_categorical(
            device.get('devicetype', 'unknown'), 'device_type'
        )
        features['os'] = self.hash_categorical(
            device.get('os', 'unknown'), 'os'
        )
        features['osv'] = self.hash_categorical(
            device.get('osv', 'unknown'), 'osv'
        )
        
        # Browser
        features['ua'] = self.hash_categorical(
            device.get('ua', 'unknown')[:50], 'ua'  # truncate UA string
        )
        
        # Connection type
        features['connectiontype'] = device.get('connectiontype', 0)
        
        # Screen dimensions
        features['w'] = device.get('w', 0)
        features['h'] = device.get('h', 0)
        features['screen_ratio'] = features['w'] / max(features['h'], 1)
        
        return features
    
    def _extract_geo_features(self, geo: Dict) -> Dict:
        """Extract geographical features"""
        features = {}
        
        # Country and region
        features['country'] = self.hash_categorical(
            geo.get('country', 'unknown'), 'country'
        )
        features['region'] = self.hash_categorical(
            geo.get('region', 'unknown'), 'region'
        )
        features['city'] = self.hash_categorical(
            geo.get('city', 'unknown'), 'city'
        )
        
        # Coordinates (binned for privacy)
        if 'lat' in geo and 'lon' in geo:
            precision = self.feature_config['geo_precision']
            features['lat_bin'] = round(geo['lat'], precision)
            features['lon_bin'] = round(geo['lon'], precision)
        else:
            features['lat_bin'] = 0.0
            features['lon_bin'] = 0.0
        
        # ZIP code
        features['zip'] = self.hash_categorical(
            geo.get('zip', 'unknown'), 'zip'
        )
        
        return features
    
    def _extract_app_features(self, app: Dict) -> Dict:
        """Extract app-related features"""
        return {
            'app_id': self.hash_categorical(app.get('id', 'unknown'), 'app'),
            'app_bundle': self.hash_categorical(app.get('bundle', 'unknown'), 'bundle'),
            'app_cat': self.hash_categorical(
                ','.join(app.get('cat', [])), 'app_cat'
            ),
            'app_paid': app.get('paid', 0),
            'supply_type': 'app'
        }
    
    def _extract_site_features(self, site: Dict) -> Dict:
        """Extract site-related features"""
        return {
            'site_id': self.hash_categorical(site.get('id', 'unknown'), 'site'),
            'site_domain': self.hash_categorical(site.get('domain', 'unknown'), 'domain'),
            'site_cat': self.hash_categorical(
                ','.join(site.get('cat', [])), 'site_cat'
            ),
            'supply_type': 'site'
        }
    
    def _extract_impression_features(self, imp: Dict) -> Dict:
        """Extract impression/ad slot features"""
        features = {}
        
        # Banner dimensions
        if 'banner' in imp:
            banner = imp['banner']
            features['banner_w'] = banner.get('w', 0)
            features['banner_h'] = banner.get('h', 0)
            features['banner_ratio'] = features['banner_w'] / max(features['banner_h'], 1)
            features['banner_area'] = features['banner_w'] * features['banner_h']
        else:
            features['banner_w'] = 0
            features['banner_h'] = 0
            features['banner_ratio'] = 0
            features['banner_area'] = 0
        
        # Floor price
        features['bidfloor'] = imp.get('bidfloor', 0.0)
        features['bidfloorcur'] = self.hash_categorical(
            imp.get('bidfloorcur', 'USD'), 'currency'
        )
        
        # Ad position
        features['pos'] = imp.get('pos', 0)
        
        return features
    
    def _extract_user_features(self, user: Dict) -> Dict:
        """Extract user-related features"""
        features = {}
        
        # User ID (hashed)
        features['user_id'] = self.hash_categorical(
            user.get('id', 'unknown'), 'user'
        )
        
        # Demographics
        features['yob'] = user.get('yob', 0)
        features['gender'] = self.hash_categorical(
            user.get('gender', 'unknown'), 'gender'
        )
        
        # Age calculation
        current_year = datetime.now().year
        if features['yob'] > 0:
            features['age'] = current_year - features['yob']
            features['age_group'] = self._age_to_group(features['age'])
        else:
            features['age'] = 0
            features['age_group'] = 0
        
        return features
    
    def _age_to_group(self, age: int) -> int:
        """Convert age to age group"""
        if age < 18:
            return 0
        elif age < 25:
            return 1
        elif age < 35:
            return 2
        elif age < 45:
            return 3
        elif age < 55:
            return 4
        else:
            return 5
    
    def add_interaction_features(self, features: Dict) -> Dict:
        """Add feature interactions"""
        enhanced_features = features.copy()
        
        # Device × Time interactions
        enhanced_features['device_hour'] = self.hash_categorical(
            f"{features.get('device_type', 0)}_{features.get('hour_of_day', 0)}", 
            'device_hour'
        )
        
        # Geo × Supply interactions
        enhanced_features['geo_supply'] = self.hash_categorical(
            f"{features.get('country', 0)}_{features.get('supply_type', 'unknown')}", 
            'geo_supply'
        )
        
        # Banner size categories
        banner_area = features.get('banner_area', 0)
        if banner_area > 300000:  # Large
            enhanced_features['banner_size_cat'] = 'large'
        elif banner_area > 100000:  # Medium
            enhanced_features['banner_size_cat'] = 'medium'
        else:  # Small
            enhanced_features['banner_size_cat'] = 'small'
        
        enhanced_features['banner_size_cat_hash'] = self.hash_categorical(
            enhanced_features['banner_size_cat'], 'banner_size'
        )
        
        return enhanced_features
    
    def process_criteo_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Process Criteo CTR dataset into feature format.
        
        Args:
            df: Criteo dataset DataFrame
            
        Returns:
            Processed DataFrame with engineered features
        """
        logger.info(f"Processing Criteo data with {len(df)} rows")
        
        # Create copy to avoid modifying original
        processed_df = df.copy()
        
        # Add synthetic time features (since Criteo doesn't have timestamps)
        processed_df['hour_of_day'] = np.random.randint(0, 24, len(df))
        processed_df['day_of_week'] = np.random.randint(0, 7, len(df))
        processed_df['is_weekend'] = (processed_df['day_of_week'] >= 5).astype(int)
        
        # Process categorical features (I1-I13 are numerical, C1-C26 are categorical)
        categorical_cols = [f'C{i}' for i in range(1, 27)]
        for col in categorical_cols:
            if col in processed_df.columns:
                processed_df[f'{col}_hash'] = processed_df[col].fillna('missing').apply(
                    lambda x: self.hash_categorical(str(x), col)
                )
        
        # Fill missing values for numerical features
        numerical_cols = [f'I{i}' for i in range(1, 14)]
        for col in numerical_cols:
            if col in processed_df.columns:
                processed_df[col] = processed_df[col].fillna(0)
        
        # Add interaction features
        if 'C1' in processed_df.columns and 'hour_of_day' in processed_df.columns:
            processed_df['C1_hour'] = processed_df.apply(
                lambda row: self.hash_categorical(f"{row['C1']}_{row['hour_of_day']}", 'C1_hour'),
                axis=1
            )
        
        logger.info(f"Feature engineering completed. Output shape: {processed_df.shape}")
        return processed_df
    
    def create_feature_matrix(self, features_list: List[Dict]) -> pd.DataFrame:
        """Convert list of feature dictionaries to DataFrame"""
        return pd.DataFrame(features_list)


def load_criteo_sample() -> pd.DataFrame:
    """
    Load a sample of Criteo dataset for development.
    Downloads if not present.
    """
    import os
    import requests
    from io import StringIO
    
    data_dir = "data"
    os.makedirs(data_dir, exist_ok=True)
    
    sample_file = os.path.join(data_dir, "criteo_sample.csv")
    
    if not os.path.exists(sample_file):
        logger.info("Generating synthetic Criteo-like sample data...")
        # Generate synthetic data that mimics Criteo format
        np.random.seed(42)
        n_samples = 10000
        
        data = {
            'click': np.random.binomial(1, 0.02, n_samples),  # 2% CTR
        }
        
        # Add numerical features (I1-I13)
        for i in range(1, 14):
            data[f'I{i}'] = np.random.exponential(1, n_samples)
        
        # Add categorical features (C1-C26)
        for i in range(1, 27):
            cardinality = np.random.randint(10, 1000)
            data[f'C{i}'] = np.random.choice([f'cat_{i}_{j}' for j in range(cardinality)], n_samples)
        
        df = pd.DataFrame(data)
        df.to_csv(sample_file, index=False)
        logger.info(f"Synthetic data saved to {sample_file}")
    else:
        logger.info(f"Loading existing data from {sample_file}")
        df = pd.read_csv(sample_file)
    
    return df


if __name__ == "__main__":
    # Demo feature engineering pipeline
    feature_builder = FeatureBuilder()
    
    # Sample OpenRTB bid request
    sample_bid_request = {
        "id": "bid_123",
        "imp": [{
            "id": "imp_1",
            "banner": {"w": 300, "h": 250},
            "bidfloor": 0.1,
            "bidfloorcur": "USD"
        }],
        "device": {
            "devicetype": 1,
            "os": "iOS",
            "osv": "14.0",
            "w": 375,
            "h": 812,
            "connectiontype": 6,
            "geo": {
                "country": "USA",
                "region": "CA",
                "city": "San Francisco",
                "lat": 37.7749,
                "lon": -122.4194
            }
        },
        "app": {
            "id": "app_123",
            "bundle": "com.example.app",
            "cat": ["IAB1", "IAB12"],
            "paid": 0
        },
        "user": {
            "id": "user_456",
            "yob": 1990,
            "gender": "M"
        }
    }
    
    # Extract features
    features = feature_builder.extract_openrtb_features(sample_bid_request)
    features = feature_builder.add_interaction_features(features)
    
    print("Extracted features:")
    for key, value in features.items():
        print(f"  {key}: {value}")
    
    # Demo with Criteo data
    criteo_df = load_criteo_sample()
    processed_df = feature_builder.process_criteo_data(criteo_df)
    print(f"\nCriteo data processed: {processed_df.shape}")
    print("Sample columns:", list(processed_df.columns)[:10])
