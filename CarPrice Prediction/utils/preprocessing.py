import os
import re
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import joblib

class CarDataPreprocessor:
    def __init__(self):
        self.preprocessor = None
        self.feature_names = None
        self.target_scaler = None  # Optional: standard scaler for target, but log transformation is usually better

    def clean_raw_data(self, df: pd.DataFrame, is_training: bool = True) -> pd.DataFrame:
        """
        Cleans the raw DataFrame:
        - Extracts brand and car_age.
        - Parses numeric values from string columns (mileage, engine, max_power).
        - Handles target column if training.
        """
        df = df.copy()

        # 1. Brand Extraction
        if 'name' in df.columns:
            df['brand'] = df['name'].apply(lambda x: str(x).split()[0].strip().title() if pd.notna(x) else 'Unknown')
        else:
            if 'brand' not in df.columns:
                df['brand'] = 'Unknown'

        # 2. Car Age Calculation (current year is 2026)
        if 'year' in df.columns:
            df['car_age'] = 2026 - df['year']
        else:
            df['car_age'] = 5  # default/median

        # 3. Clean numeric columns with units
        # Mileage: e.g., "23.4 kmpl" or "20.0 km/kg" -> 23.4
        def clean_mileage(val):
            if pd.isna(val):
                return np.nan
            val_str = str(val).lower()
            match = re.search(r'([\d\.]+)', val_str)
            return float(match.group(1)) if match else np.nan

        if 'mileage' in df.columns:
            df['mileage'] = df['mileage'].apply(clean_mileage)

        # Engine: e.g., "1248 CC" -> 1248
        def clean_engine(val):
            if pd.isna(val):
                return np.nan
            val_str = str(val).lower()
            match = re.search(r'(\d+)', val_str)
            return float(match.group(1)) if match else np.nan

        if 'engine' in df.columns:
            df['engine'] = df['engine'].apply(clean_engine)

        # Max Power: e.g., "74 bhp" or "74" -> 74.0
        def clean_power(val):
            if pd.isna(val):
                return np.nan
            val_str = str(val).strip().lower()
            if val_str == 'null' or val_str == '' or val_str == 'bhp':
                return np.nan
            match = re.search(r'([\d\.]+)', val_str)
            return float(match.group(1)) if match else np.nan

        if 'max_power' in df.columns:
            df['max_power'] = df['max_power'].apply(clean_power)

        # Drop columns we don't need for the model
        columns_to_drop = ['torque', 'name', 'year', 'seller_type']
        for col in columns_to_drop:
            if col in df.columns:
                df = df.drop(columns=[col])

        # If training, drop duplicate rows
        if is_training:
            df = df.drop_duplicates()

        return df

    def handle_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Removes extreme outliers from the dataset based on IQR for km_driven and selling_price.
        """
        df = df.copy()
        
        # We only remove outliers during training on selling_price and km_driven
        for col in ['selling_price', 'km_driven']:
            if col in df.columns:
                q1 = df[col].quantile(0.25)
                q3 = df[col].quantile(0.75)
                iqr = q3 - q1
                lower_bound = q1 - 1.5 * iqr
                upper_bound = q3 + 1.5 * iqr
                # Prevent negative prices/mileages
                lower_bound = max(0, lower_bound)
                
                # Keep within bounds, but make bounds generous for high-end cars
                if col == 'selling_price':
                    # Support high-end cars but filter extreme noise (e.g. price > 1.5 crore if most are < 10L)
                    upper_bound = df[col].quantile(0.99)
                df = df[(df[col] >= lower_bound) & (df[col] <= upper_bound)]
                
        return df

    def fit_transform(self, df: pd.DataFrame):
        """
        Fits the preprocessing pipeline on the input DataFrame and transforms it.
        Returns X_processed, y, and the preprocessor instance.
        """
        # Clean the data
        cleaned_df = self.clean_raw_data(df, is_training=True)
        
        # Handle outliers
        cleaned_df = self.handle_outliers(cleaned_df)

        # Split features and target
        X = cleaned_df.drop(columns=['selling_price'])
        # Use log transformation on the target to stabilize variance (optional but recommended for prices)
        y = np.log1p(cleaned_df['selling_price'])

        # Define columns by type
        numeric_features = ['km_driven', 'mileage', 'engine', 'max_power', 'seats', 'car_age']
        categorical_features = ['brand', 'fuel', 'transmission', 'owner']

        # Preprocessing pipelines for numeric and categorical data
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])

        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])

        # Combine into ColumnTransformer
        self.preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, numeric_features),
                ('cat', categorical_transformer, categorical_features)
            ]
        )

        # Fit and transform
        X_processed = self.preprocessor.fit_transform(X)

        # Extract names for features
        cat_encoder = self.preprocessor.named_transformers_['cat'].named_steps['onehot']
        cat_features_encoded = cat_encoder.get_feature_names_out(categorical_features).tolist()
        self.feature_names = numeric_features + cat_features_encoded

        return X_processed, y.values

    def transform(self, df: pd.DataFrame):
        """
        Transforms raw data using the fitted preprocessor pipeline.
        Used during evaluation/prediction.
        """
        if self.preprocessor is None:
            raise RuntimeError("Preprocessor has not been fitted yet! Run fit_transform first.")
        
        cleaned_df = self.clean_raw_data(df, is_training=False)
        
        # Ensure we don't have the target column
        if 'selling_price' in cleaned_df.columns:
            X = cleaned_df.drop(columns=['selling_price'])
        else:
            X = cleaned_df

        return self.preprocessor.transform(X)

    def save(self, filepath: str):
        """
        Saves the fitted preprocessor object to a pickle/joblib file.
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self, filepath)
        print(f"Saved preprocessor to: {filepath}")

    @staticmethod
    def load(filepath: str):
        """
        Loads the preprocessor object from a pickle/joblib file.
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Preprocessor file not found at: {filepath}")
        return joblib.load(filepath)
