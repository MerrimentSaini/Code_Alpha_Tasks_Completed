import os
import sys
import threading
import numpy as np
import pandas as pd
import joblib
from flask import Flask, render_template, request, jsonify

# Ensure local imports work
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.preprocessing import CarDataPreprocessor
from main import run_training_pipeline

app = Flask(__name__)

# Global variable to track training status
is_training = False
training_error = None

@app.route('/')
def index():
    """
    Renders the main dashboard page.
    Checks if the model is trained and passes status to the frontend.
    """
    model_exists = os.path.exists("model/best_model.pkl") and os.path.exists("model/preprocessor.pkl")
    
    # Load metadata if exists
    metadata = {}
    if model_exists:
        try:
            with open("model/metadata.json", "r") as f:
                import json
                metadata = json.load(f)
        except Exception as e:
            print(f"Error loading metadata: {e}")
            
    return render_template(
        'index.html', 
        model_exists=model_exists, 
        is_training=is_training,
        metadata=metadata
    )

@app.route('/predict', methods=['POST'])
def predict():
    """
    Handles price prediction request via JSON API.
    """
    # Check if model exists
    model_path = "model/best_model.pkl"
    preprocessor_path = "model/preprocessor.pkl"
    if not os.path.exists(model_path) or not os.path.exists(preprocessor_path):
        return jsonify({"success": False, "error": "Model has not been trained yet. Please train it first."}), 400

    try:
        data = request.json
        
        # Read parameters from request JSON
        brand = data.get('brand', 'Maruti').strip().title()
        year = int(data.get('year', 2018))
        km_driven = int(data.get('km_driven', 50000))
        fuel = data.get('fuel', 'Petrol')
        transmission = data.get('transmission', 'Manual')
        owner = data.get('owner', 'First Owner')
        mileage = float(data.get('mileage', 20.0))
        engine = float(data.get('engine', 1200.0))
        max_power = float(data.get('max_power', 80.0))
        seats = float(data.get('seats', 5.0))

        # Build raw DataFrame for preprocessor
        car_dict = {
            'name': [f"{brand} Car"],
            'year': [year],
            'km_driven': [km_driven],
            'fuel': [fuel],
            'transmission': [transmission],
            'owner': [owner],
            'mileage': [f"{mileage} kmpl"],
            'engine': [f"{engine} CC"],
            'max_power': [f"{max_power} bhp"],
            'seats': [seats]
        }
        
        single_df = pd.DataFrame(car_dict)
        
        # Load preprocessor and model
        preprocessor = CarDataPreprocessor.load(preprocessor_path)
        model = joblib.load(model_path)
        
        # Transform and Predict
        X_single = preprocessor.transform(single_df)
        log_pred = model.predict(X_single)
        predicted_price = np.expm1(log_pred)[0]
        
        # Format the result nicely
        return jsonify({
            "success": True,
            "prediction": float(predicted_price),
            "formatted_prediction": f"₹{predicted_price:,.2f}",
            "lakhs_prediction": f"{predicted_price/100000:.2f} Lakhs"
        })

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/train', methods=['POST'])
def train():
    """
    Triggers model training in a background thread.
    """
    global is_training, training_error
    if is_training:
        return jsonify({"success": False, "message": "Training is already in progress."})

    is_training = True
    training_error = None

    def training_thread():
        global is_training, training_error
        try:
            run_training_pipeline()
        except Exception as e:
            training_error = str(e)
            print(f"Background training error: {e}")
        finally:
            is_training = False

    thread = threading.Thread(target=training_thread)
    thread.start()

    return jsonify({"success": True, "message": "Model training initiated successfully in the background."})

@app.route('/status', methods=['GET'])
def status():
    """
    Returns current training status.
    """
    model_exists = os.path.exists("model/best_model.pkl") and os.path.exists("model/preprocessor.pkl")
    return jsonify({
        "is_training": is_training,
        "model_exists": model_exists,
        "error": training_error
    })

if __name__ == '__main__':
    # Run the web server
    print("=" * 60)
    print("  CAR PRICE PREDICTION LOCAL WEB SERVER STARTED")
    print("  Access dashboard at: http://localhost:5000")
    print("=" * 60)
    app.run(host='0.0.0.0', port=5000, debug=True)
