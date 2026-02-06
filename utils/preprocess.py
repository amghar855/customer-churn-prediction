import pickle
import numpy as np
import os

def load_feature_order(filepath='feature_order.pkl'):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Feature order file not found at {filepath}")
    with open(filepath, 'rb') as f:
        feature_order = pickle.load(f)
    return feature_order

def preprocess_input(data, feature_order_path='feature_order.pkl'):
    """
    Robust preprocessing for Inference:
    1. Handles Geography One-Hot Encoding (Germany, Spain). France is implicit (0,0).
    2. Handles Gender Label Encoding (Male=1, Female=0 or vice versa, need to match notebook logic).
       Common standard: Female=0, Male=1 or LabelEncoder alpha order: Female=0, Male=1.
    3. Handles Yes/No to 1/0 conversion.
    4. Reorders strictly according to feature_order.pkl.
    """
    feature_order = load_feature_order(feature_order_path)
    
    processed = {}
    
    # 1. Base Numerical Fields
    processed['CreditScore'] = float(data.get('CreditScore', 0))
    processed['Age'] = float(data.get('Age', 0))
    processed['Tenure'] = float(data.get('Tenure', 0))
    processed['Balance'] = float(data.get('Balance', 0))
    processed['NumOfProducts'] = float(data.get('NumOfProducts', 1))
    processed['EstimatedSalary'] = float(data.get('EstimatedSalary', 0))
    
    # 2. Gender Encoding (Assuming LabelEncoder: Female=0, Male=1)
    # Check feature list from inspection: 'Gender' exists.
    gender_input = data.get('Gender', '').lower()
    if gender_input in ['male', '1']:
        processed['Gender'] = 1
    else: 
        # Default to Female (0) if 'female' or anything else
        processed['Gender'] = 0
        
    # 3. Boolean/Binary Fields (HasCrCard, IsActiveMember)
    # Input might be "Yes"/"No" or "1"/"0"
    for field in ['HasCrCard', 'IsActiveMember']:
        val = str(data.get(field, '')).lower()
        if val in ['yes', '1', 'true']:
            processed[field] = 1
        else:
            processed[field] = 0
            
    # 4. Geography One-Hot Encoding
    # Model expects: ['Geography_Germany', 'Geography_Spain']
    # France is the dropped dummy.
    geo_input = data.get('Geography', '').capitalize()
    
    processed['Geography_Germany'] = 1 if geo_input == 'Germany' else 0
    processed['Geography_Spain'] = 1 if geo_input == 'Spain' else 0
    # Geography_France is implicit (both above are 0)
    
    # 5. Strict Reordering & Final Array Creation
    ordered_values = []
    missing_cols = []
    
    for feature in feature_order:
        if feature in processed:
            ordered_values.append(processed[feature])
        else:
            # Critical fallback: If model has a feature we didn't calculate e.g., 'Geography_France' if it WASN'T dropped.
            # But inspection showed it wasn't there. 
            # If unexpected feature appears, fill with 0 and warn.
            ordered_values.append(0)
            missing_cols.append(feature)
            
    if missing_cols:
        print(f"Warning: Missing features filled with 0: {missing_cols}")

    return np.array([ordered_values])
