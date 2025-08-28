import pandas as pd
import logging
from pathlib import Path
from typing import Dict, Any, Optional
import time

logger = logging.getLogger(__name__)

class DataService:
    """Handles demographic data loading and caching"""
    
    def __init__(self, data_path: str = "data"):
        self.data_path = Path(data_path)
        self.demographics_cache = {}
        self.demographics_df = None
        self._load_demographics()

    def _load_demographics(self):
        """Load demographic data from CSV"""
        try:
            demo_file = self.data_path / "zipcode_demographics.csv"
            if not demo_file.exists():
                raise FileNotFoundError(f"Demographics file not found: {demo_file}")
            
            self.demographics_df = pd.read_csv(demo_file)
            logger.info(f"Demographics loaded: {len(self.demographics_df)} zipcodes")
            
            # Cache demographics by zipcode for faster lookup
            for _, row in self.demographics_df.iterrows():
                zipcode = str(row['zipcode']).zfill(5)  # Ensure 5-digit format
                demo_data = {}
                
                # Add all demographic columns with 'demo_' prefix
                for col in row.index:
                    if col != 'zipcode':
                        demo_data[f'demo_{col}'] = float(row[col]) if pd.notna(row[col]) else 0.0
                
                self.demographics_cache[zipcode] = demo_data
            
            logger.info(f"Demographics cached for {len(self.demographics_cache)} zipcodes")
            
        except Exception as e:
            logger.error(f"Failed to load demographics: {e}")
            # Initialize empty cache to prevent crashes
            self.demographics_cache = {}

    def get_demographics(self, zipcode: str) -> Dict[str, Any]:
        """
        Get demographic data for a given zipcode
        """
        zipcode = str(zipcode).zfill(5)  # Ensure 5-digit format
        
        if zipcode in self.demographics_cache:
            return self.demographics_cache[zipcode].copy()
        else:
            logger.warning(f"Demographics not found for zipcode: {zipcode}")
            # Return default demographic values
            return {
                'demo_median_income': 50000.0,
                'demo_population': 10000.0,
                'demo_median_age': 35.0,
                'demo_pct_college': 0.3
            }

    def is_ready(self) -> bool:
        """Check if data service is ready"""
        return len(self.demographics_cache) > 0

    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        return {
            "cached_zipcodes": len(self.demographics_cache),
            "demographics_loaded": self.demographics_df is not None
        }