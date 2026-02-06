import pickle
import pandas as pd
import sklearn
import sys

print(f"Python version: {sys.version}")
print(f"Pandas version: {pd.__version__}")
print(f"Scikit-learn version: {sklearn.__version__}")

try:
    with open('feature_order.pkl', 'rb') as f:
        feature_order = pickle.load(f)
    print("\nFeature Order Content:")
    print(feature_order)
except Exception as e:
    print(f"\nError loading feature_order.pkl: {e}")

try:
    with open('random_forest_model.pkl', 'rb') as f:
        model = pickle.load(f)
    print("\nModel Type:", type(model))
    print("Model Params:", model.get_params())
    
    if hasattr(model, 'n_features_in_'):
        print("Number of features expected:", model.n_features_in_)
    if hasattr(model, 'feature_names_in_'):
        print("Feature names in model:", model.feature_names_in_)
        
except Exception as e:
    print(f"\nError loading random_forest_model.pkl: {e}")
