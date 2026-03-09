import numpy as np


class DataPreprocessor:
    """Data preprocessing utilities for bank deposit prediction."""
    
    @staticmethod
    def prepare_simple_input(age, balance, housing, loan):
        """Prepare input data for 4-feature model."""
        return np.array([[age, balance, housing, loan]])
    
    @staticmethod
    def scale_input(data, scaler):
        """Scale input data using fitted scaler."""
        return scaler.transform(data)
    
    @staticmethod
    def validate_input(age, balance, housing, loan):
        """Validate input values."""
        errors = []
        
        if age < 18 or age > 95:
            errors.append("Age must be between 18 and 95")
        if housing not in [0, 1]:
            errors.append("Housing must be 0 or 1")
        if loan not in [0, 1]:
            errors.append("Loan must be 0 or 1")
        
        return errors
