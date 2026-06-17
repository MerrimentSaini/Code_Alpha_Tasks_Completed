import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import joblib

def evaluate_predictions(y_true_log, y_pred_log):
    """
    Computes R2, MAE, and MSE in both log scale and original price scale.
    """
    # Original scale evaluations
    y_true = np.expm1(y_true_log)
    y_pred = np.expm1(y_pred_log)
    
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    
    return {
        "R2": float(r2),
        "MAE": float(mae),
        "MSE": float(mse),
        "RMSE": float(rmse)
    }

def train_and_evaluate_models(X, y, feature_names):
    """
    Splits the data into 80/20 train/test, trains multiple regression models,
    evaluates them, and returns the best model.
    """
    print("Splitting data into 80% train and 20% test sets...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Initialize models
    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree Regressor": DecisionTreeRegressor(random_state=42),
        "Random Forest Regressor": RandomForestRegressor(random_state=42, n_estimators=100)
    }

    results = {}
    trained_models = {}

    print("\nTraining and evaluating base models:")
    print("-" * 60)
    
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        trained_models[name] = model
        
        # Predict on test
        y_pred_log = model.predict(X_test)
        metrics = evaluate_predictions(y_test, y_pred_log)
        results[name] = metrics
        
        print(f"{name} Results:")
        print(f"  - R² Score: {metrics['R2']:.4f}")
        print(f"  - MAE (Mean Absolute Error): Rs. {metrics['MAE']:,.2f}")
        print(f"  - RMSE (Root Mean Squared Error): Rs. {metrics['RMSE']:,.2f}")
        print("-" * 60)

    # Convert results to DataFrame for comparison
    results_df = pd.DataFrame(results).T
    print("\nModel Comparison Summary:")
    print(results_df[['R2', 'MAE', 'RMSE']])

    # Find the best model based on R2 score
    best_model_name = results_df['R2'].idxmax()
    print(f"\nBest Performing Base Model: {best_model_name}")

    return X_train, X_test, y_train, y_test, trained_models[best_model_name], best_model_name, results[best_model_name]

def optimize_model(best_model, best_model_name, X_train, y_train, X_test, y_test):
    """
    Performs hyperparameter tuning via GridSearchCV for the best model.
    """
    print(f"\nOptimizing hyper-parameters for {best_model_name}...")
    
    # Configure parameter grids depending on the best model type
    if "Random Forest" in best_model_name:
        param_grid = {
            'n_estimators': [50, 100, 150],
            'max_depth': [None, 10, 20],
            'min_samples_split': [2, 5]
        }
        grid_search = GridSearchCV(
            estimator=RandomForestRegressor(random_state=42),
            param_grid=param_grid,
            cv=3,
            n_jobs=-1,
            scoring='r2',
            verbose=1
        )
    elif "Decision Tree" in best_model_name:
        param_grid = {
            'max_depth': [None, 5, 10, 15, 20],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        }
        grid_search = GridSearchCV(
            estimator=DecisionTreeRegressor(random_state=42),
            param_grid=param_grid,
            cv=5,
            n_jobs=-1,
            scoring='r2',
            verbose=1
        )
    else:
        # Linear Regression has fewer hyper-parameters to tune, just fit intercept
        param_grid = {'fit_intercept': [True, False]}
        grid_search = GridSearchCV(
            estimator=LinearRegression(),
            param_grid=param_grid,
            cv=5,
            n_jobs=-1,
            scoring='r2',
            verbose=1
        )

    grid_search.fit(X_train, y_train)
    print(f"Optimal parameters found: {grid_search.best_params_}")
    
    tuned_model = grid_search.best_estimator_
    
    # Evaluate tuned model
    y_pred_log = tuned_model.predict(X_test)
    tuned_metrics = evaluate_predictions(y_test, y_pred_log)
    
    print("\nTuned Model Evaluation:")
    print(f"  - R² Score: {tuned_metrics['R2']:.4f}")
    print(f"  - MAE (Mean Absolute Error): Rs. {tuned_metrics['MAE']:,.2f}")
    print(f"  - RMSE (Root Mean Squared Error): Rs. {tuned_metrics['RMSE']:,.2f}")
    
    return tuned_model, tuned_metrics, grid_search.best_params_

def save_model_artifacts(model, preprocessor, metrics, best_params, feature_names, save_dir="model"):
    """
    Saves the trained model, preprocessor object, and metadata JSON.
    """
    os.makedirs(save_dir, exist_ok=True)
    
    model_path = os.path.join(save_dir, "best_model.pkl")
    preprocessor_path = os.path.join(save_dir, "preprocessor.pkl")
    metadata_path = os.path.join(save_dir, "metadata.json")
    
    # Save objects
    joblib.dump(model, model_path)
    joblib.dump(preprocessor, preprocessor_path)
    
    # Feature importances (only for tree-based models)
    feature_importances = {}
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        sorted_indices = np.argsort(importances)[::-1]
        for idx in sorted_indices[:15]:  # top 15 features
            feature_importances[feature_names[idx]] = float(importances[idx])

    # Save metadata
    metadata = {
        "metrics": metrics,
        "best_hyperparameters": best_params,
        "feature_names": feature_names,
        "top_features": feature_importances
    }
    
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=4)
        
    print(f"\nSaved all artifacts to '{save_dir}/':")
    print(f"  - Trained Model: {model_path}")
    print(f"  - Data Preprocessor: {preprocessor_path}")
    print(f"  - Model Metadata: {metadata_path}")
