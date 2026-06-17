import os
import urllib.request
import pandas as pd

# List of redundant public raw CSV links for Car details v3 dataset
DATASET_URLS = [
    "https://raw.githubusercontent.com/StatguyUser/feature_engineering_and_selection_for_explanable_models/master/Car%20details%20v3.csv",
    "https://raw.githubusercontent.com/chandanverma07/DataSets/master/Car%20details%20v3.csv",
    "https://raw.githubusercontent.com/narencastellon/Mi-Dataset/main/Car%20details%20v3.csv",
    "https://raw.githubusercontent.com/haverstein/CarDekho-Analysis/master/Car%20details%20v3.csv"
]

def download_dataset(destination_dir="data", filename="car_details.csv"):
    """
    Downloads the CarDekho v3 dataset if it does not already exist.
    Tries multiple fallback URLs in case one is unavailable.
    """
    os.makedirs(destination_dir, exist_ok=True)
    destination_path = os.path.join(destination_dir, filename)

    if os.path.exists(destination_path):
        print(f"Dataset already exists at: {destination_path}")
        return destination_path

    print("Attempting to download Car details dataset from public GitHub sources...")
    
    for url in DATASET_URLS:
        try:
            print(f"Trying to download from: {url}")
            # Use urllib to request and download the CSV
            # Add user-agent header to avoid simple blocking rules
            req = urllib.request.Request(
                url, 
                headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
            )
            with urllib.request.urlopen(req) as response, open(destination_path, 'wb') as out_file:
                out_file.write(response.read())
            
            # Simple validation: Can pandas read it?
            df = pd.read_csv(destination_path)
            if not df.empty and 'selling_price' in df.columns:
                print(f"Success! Dataset downloaded and verified. Shape: {df.shape}")
                return destination_path
            else:
                raise ValueError("Downloaded file is empty or missing 'selling_price' column.")
                
        except Exception as e:
            print(f"Failed to download from {url}. Error: {e}")
            if os.path.exists(destination_path):
                os.remove(destination_path)
    
    raise RuntimeError(
        "Failed to download the dataset from all available sources. "
        "Please check your internet connection or verify the URL links."
    )

def load_data(filepath):
    """
    Loads dataset from a CSV path into a pandas DataFrame.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")
    return pd.read_csv(filepath)

if __name__ == "__main__":
    # Test script directly
    try:
        download_dataset()
    except Exception as exc:
        print(f"Test run failed: {exc}")
