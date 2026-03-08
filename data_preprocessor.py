"""
Data Preprocessing Module for Bank Term Deposit Prediction
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib


class DataPreprocessor:
    """Preprocessing utilities for model inputs"""
    
    @staticmethod
    def validate_input(age, balance, housing, loan):
        """Validate user inputs"""
        if not (18 <= age <= 95):
            raise ValueError(f"Age must be between 18 and 95, got {age}")
        if housing not in [0, 1]:
            raise ValueError(f"Housing must be 0 or 1, got {housing}")
        if loan not in [0, 1]:
            raise ValueError(f"Loan must be 0 or 1, got {loan}")
        return True
    
    @staticmethod
    def prepare_simple_input(age, balance, housing, loan):
        """Prepare 4-feature input for model prediction"""
        DataPreprocessor.validate_input(age, balance, housing, loan)
        data = np.array([[age, balance, housing, loan]])
        return data
    
    @staticmethod
    def scale_input(data, scaler):
        """Scale input using fitted StandardScaler"""
        return scaler.transform(data)
