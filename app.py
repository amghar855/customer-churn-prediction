from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
import os
import sys

# Add current directory to path for imports
sys.path.append(os.getcwd())

from utils.preprocess import preprocess_input

app = Flask(__name__)

# Load Model
MODEL_PATH = 'random_forest_model.pkl'
try:
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    print("Model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'GET':
        return render_template('predict.html')

    if not model:
        return jsonify({'error': 'Model not loaded'}), 500
    
    try:
        data = request.form.to_dict()
        # Convert numeric fields from strings to floats/ints
        # Note: preprocess_input expects dictionary with correct keys
        # We need to ensure the values are numeric types
        
        # Simple heuristic to convert standard fields, though 'preprocess_input'
        # logic in this simplified version expects raw values that it might just reorder.
        # But sklearn models expect text values to be encoded. 
        # The user said "Expect already-encoded numerical values", 
        # so we assume the frontend sends IDs or numbers.
        
        for key in data:
            try:
                if '.' in data[key]:
                    data[key] = float(data[key])
                else:
                    data[key] = int(data[key])
            except ValueError:
                pass # Keep as string if conversion fails (though unlikely for encoded input)

        processed_data = preprocess_input(data)
        prediction = model.predict(processed_data)[0]
        probability = model.predict_proba(processed_data)[0][1] # Probability of Churn (1)
        
        return jsonify({
            'prediction': int(prediction),
            'probability': float(probability)
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 400

from utils.analytics import get_analytics_data

@app.route('/dashboard')
def dashboard():
    analytics = get_analytics_data()
    return render_template('dashboard.html', data=analytics)

if __name__ == '__main__':
    app.run(debug=True, port=5000)
