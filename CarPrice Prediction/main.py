import os
import sys
import argparse
import pandas as pd
import numpy as np
import joblib

# Add current directory to path just in case
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.data_loader import download_dataset, load_data
from utils.preprocessing import CarDataPreprocessor
from utils.visualization import generate_eda_plots
from utils.models import train_and_evaluate_models, optimize_model, save_model_artifacts

def run_training_pipeline():
    """
    Downloads dataset, preprocesses, runs EDA plots, trains, compares, 
    optimizes the best model, and saves all artifacts.
    """
    print("=" * 60)
    print("        STARTING CAR PRICE ML PIPELINE        ")
    print("=" * 60)

    # 1. Download data
    dataset_path = download_dataset(destination_dir="data", filename="car_details.csv")
    
    # 2. Load data
    df = load_data(dataset_path)
    print(f"Loaded dataset successfully. Shape: {df.shape}")
    print("\nDataset Info:")
    df.info()
    print("\nSummary Statistics:")
    print(df.describe())

    # 3. Generate EDA plots
    # We save plots to static/plots so the web app can serve them easily!
    generate_eda_plots(df, output_dir="static/plots")

    # 4. Preprocess data
    print("\nPreprocessing data (cleaning, feature engineering, scaling)...")
    preprocessor = CarDataPreprocessor()
    X, y = preprocessor.fit_transform(df)
    print(f"Data preprocessed successfully. Feature Matrix X shape: {X.shape}")

    # 5. Train & Evaluate base models
    X_train, X_test, y_train, y_test, best_base_model, best_model_name, best_metrics = \
        train_and_evaluate_models(X, y, preprocessor.feature_names)

    # 6. Hyperparameter Optimization on the best model
    tuned_model, tuned_metrics, best_params = optimize_model(
        best_base_model, best_model_name, X_train, y_train, X_test, y_test
    )

    # 7. Save model and preprocessor artifacts
    save_model_artifacts(
        model=tuned_model,
        preprocessor=preprocessor,
        metrics=tuned_metrics,
        best_params=best_params,
        feature_names=preprocessor.feature_names,
        save_dir="model"
    )

    print("\n" + "=" * 60)
    print("        ML PIPELINE RUN COMPLETED SUCCESSFULLY        ")
    print("=" * 60)

def predict_single_car_interactive():
    """
    Loads saved model and runs prediction interactively via the terminal.
    """
    model_path = "model/best_model.pkl"
    preprocessor_path = "model/preprocessor.pkl"

    if not os.path.exists(model_path) or not os.path.exists(preprocessor_path):
        print("\n[WARNING] Model or preprocessor not found. Please train the model first.")
        choice = input("Would you like to run training now? (y/n): ").strip().lower()
        if choice == 'y':
            run_training_pipeline()
        else:
            return

    # Load artifacts
    print("\nLoading model artifacts...")
    model = joblib.load(model_path)
    preprocessor = CarDataPreprocessor.load(preprocessor_path)
    print("Artifacts loaded successfully!")

    print("\n" + "-" * 50)
    print("            Enter Car Specifications            ")
    print("-" * 50)

    try:
        # Prompt user for specifications
        brand = input("Brand (e.g. Maruti, Hyundai, Honda, Toyota, BMW, Tata): ").strip().title()
        year = int(input("Year of Manufacture (e.g. 2018): "))
        km_driven = int(input("Kilometers Driven (e.g. 45000): "))
        
        print("\nFuel Types: [1] Diesel  [2] Petrol  [3] CNG  [4] LPG")
        fuel_map = {"1": "Diesel", "2": "Petrol", "3": "CNG", "4": "LPG"}
        fuel_idx = input("Select fuel type number: ").strip()
        fuel = fuel_map.get(fuel_idx, "Petrol")

        print("\nTransmission: [1] Manual  [2] Automatic")
        trans_map = {"1": "Manual", "2": "Automatic"}
        trans_idx = input("Select transmission number: ").strip()
        transmission = trans_map.get(trans_idx, "Manual")

        print("\nOwner Type: [1] First Owner  [2] Second Owner  [3] Third Owner  [4] Fourth & Above Owner  [5] Test Drive Car")
        owner_map = {
            "1": "First Owner",
            "2": "Second Owner",
            "3": "Third Owner",
            "4": "Fourth & Above Owner",
            "5": "Test Drive Car"
        }
        owner_idx = input("Select owner type number: ").strip()
        owner = owner_map.get(owner_idx, "First Owner")

        mileage = float(input("Mileage (in kmpl or km/kg, e.g. 19.5): "))
        engine = float(input("Engine Capacity (in CC, e.g. 1197): "))
        max_power = float(input("Max Power (in bhp, e.g. 83): "))
        seats = float(input("Number of Seats (e.g. 5): "))

        # Build raw DataFrame for preprocessing
        car_dict = {
            'name': [f"{brand} Car"], # name cleaner will extract brand from first word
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
        
        # Preprocess using the loaded preprocessor
        X_single = preprocessor.transform(single_df)
        
        # Predict price (model outputs log-transformed price)
        log_pred = model.predict(X_single)
        predicted_price = np.expm1(log_pred)[0]

        print("\n" + "=" * 50)
        print("                 PREDICTION RESULTS                ")
        print("-" * 50)
        print(f" Vehicle: {year} {brand}")
        print(f" Specifications: {fuel} | {transmission} | {owner} | {seats:.0f} Seats")
        print(f" Mileage/Power/Engine: {mileage} kmpl | {max_power} bhp | {engine:.0f} CC")
        print("-" * 50)
        print(f" Predicted Resale Price: Rs. {predicted_price:,.2f} (approx Lakhs: {predicted_price/100000:.2f})")
        print("=" * 50 + "\n")

    except ValueError as e:
        print(f"\n[ERROR] Invalid input value: {e}. Please enter numeric values where expected.")
    except Exception as e:
        print(f"\n[ERROR] Prediction failed: {e}")

def main():
    parser = argparse.ArgumentParser(description="Car Price Prediction with Machine Learning")
    parser.add_argument("--train", action="store_true", help="Run the full machine learning training pipeline")
    parser.add_argument("--server", action="store_true", help="Launch the Flask local web server")
    args = parser.parse_args()

    # Perform action based on flags
    if args.train:
        run_training_pipeline()
        sys.exit(0)
    elif args.server:
        print("Launching local web app server...")
        os.system("python app.py")
        sys.exit(0)

    # Otherwise show interactive terminal menu
    while True:
        print("=" * 55)
        print("    CAR PRICE PREDICTION SYSTEM - MAIN MENU    ")
        print("=" * 55)
        print("1. Run Training Pipeline (Download, Analyze, Train)")
        print("2. Predict Car Price (Interactive CLI)")
        print("3. Start Web Dashboard (Localhost Application)")
        print("4. Exit")
        print("=" * 55)
        
        choice = input("Enter choice (1-4): ").strip()
        
        if choice == "1":
            run_training_pipeline()
        elif choice == "2":
            predict_single_car_interactive()
        elif choice == "3":
            print("\nStarting local web app server... (Ctrl+C to stop)")
            # Execute app.py in a separate process or direct execution
            try:
                import subprocess
                subprocess.run([sys.executable, "app.py"])
            except KeyboardInterrupt:
                print("\nWeb server stopped.")
        elif choice == "4":
            print("\nThank you for using the Car Price Prediction System! Goodbye.")
            break
        else:
            print("\n[ERROR] Invalid choice. Please enter a number between 1 and 4.\n")

if __name__ == "__main__":
    main()
