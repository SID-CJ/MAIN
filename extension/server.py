from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import joblib
import numpy as np
import os
import sys

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Load the model and vectorizer
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'public', 'char_svm_model.pkl')
VECTORIZER_PATH = os.path.join(os.path.dirname(__file__), 'public', 'char_svm_vectorizer.pkl')

model = None
vectorizer = None

def load_object(path, name):
    obj = None
    try:
        print(f"Loading {name} from {path}")
        with open(path, 'rb') as f:
            obj = pickle.load(f)
        print(f"✓ {name} loaded successfully using pickle")
    except Exception as e:
        print(f"DEBUG: Pickle load for {name} failed: {e}")
        try:
            obj = joblib.load(path)
            print(f"✓ {name} loaded successfully using joblib")
        except Exception as e2:
            print(f"✗ Error loading {name}: {e2}")
    return obj

model = load_object(MODEL_PATH, "Model")
vectorizer = load_object(VECTORIZER_PATH, "Vectorizer")

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({
            'error': 'Model not loaded. Please check char_svm_model.pkl',
            'is_dangerous': False
        }), 500
        
    if vectorizer is None:
         return jsonify({
            'error': 'Vectorizer not loaded. Please check char_svm_vectorizer.pkl',
            'is_dangerous': False
        }), 500
    
    try:
        data = request.json
        url = data.get('url', '')
        
        if not url:
            return jsonify({'error': 'No URL provided'}), 400
        
        # Transform URL using the vectorizer
        features = vectorizer.transform([url])
        
        # Make prediction
        prediction = model.predict(features)[0]
        
        # Get probability if available
        confidence = None
        try:
            if hasattr(model, 'predict_proba'):
                probability = model.predict_proba(features)[0]
                confidence = float(max(probability))
            elif hasattr(model, 'decision_function'):
                # For LinearSVC, decision_function gives distance to hyperplane
                score = model.decision_function(features)[0]
                # Convert to probability-like score (sigmoid)
                confidence = 1 / (1 + np.exp(-score))
                if prediction == 0:
                     confidence = 1 - confidence 
        except:
            confidence = None
        
        is_dangerous = bool(prediction == 1) 
        
        return jsonify({
            'url': url,
            'is_dangerous': is_dangerous,
            'prediction': int(prediction),
            'confidence': confidence
        })
    
    except Exception as e:
        print(f"Prediction error: {e}")
        return jsonify({
            'error': str(e),
            'is_dangerous': False
        }), 500

@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'ok',
        'model_loaded': model is not None,
        'vectorizer_loaded': vectorizer is not None
    })

if __name__ == '__main__':
    print("Starting Flask server on http://localhost:5000")
    print(f"Model path: {MODEL_PATH}")
    print(f"Vectorizer path: {VECTORIZER_PATH}")
    app.run(debug=True, port=5000)
