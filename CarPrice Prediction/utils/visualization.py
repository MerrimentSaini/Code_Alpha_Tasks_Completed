import os
import matplotlib
matplotlib.use('Agg') # Force non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

# Set standard plotting style for premium aesthetics
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("muted")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
plt.rcParams['axes.edgecolor'] = '#cccccc'
plt.rcParams['axes.linewidth'] = 0.8

def generate_eda_plots(df: pd.DataFrame, output_dir="static/plots"):
    """
    Generates and saves the required EDA plots to the output directory.
    Uses preprocessed features for accurate plots.
    """
    os.makedirs(output_dir, exist_ok=True)
    print(f"Generating EDA plots and saving them to: {output_dir}")

    # Prepare temporary cleaned columns for plotting
    plot_df = df.copy()
    
    # Simple unit stripping for plotting
    for col, unit in [('mileage', 'kmpl'), ('engine', 'CC'), ('max_power', 'bhp')]:
        if col in plot_df.columns:
            plot_df[col] = plot_df[col].astype(str).str.extract(r'([\d\.]+)').astype(float)
            
    if 'year' in plot_df.columns:
        plot_df['car_age'] = 2026 - plot_df['year']

    # Remove extreme outliers in price just for better visualization scale
    q_price = plot_df['selling_price'].quantile(0.99)
    viz_df = plot_df[plot_df['selling_price'] <= q_price].copy()

    # 1. Price Distribution
    plt.figure(figsize=(10, 6))
    sns.histplot(viz_df['selling_price'] / 100000, kde=True, color='#1f77b4', bins=30, alpha=0.7)
    plt.title("Distribution of Car Selling Prices", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Selling Price (in Lakhs INR)", fontsize=12)
    plt.ylabel("Count / Density", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "price_distribution.png"), dpi=300)
    plt.close()

    # 2. Correlation Heatmap
    plt.figure(figsize=(10, 8))
    numeric_cols = viz_df.select_dtypes(include=[np.number]).columns
    # Drop year as we have car_age
    cols_for_corr = [c for c in numeric_cols if c not in ['year', 'seats']]
    corr_matrix = viz_df[cols_for_corr].corr()
    
    sns.heatmap(
        corr_matrix, 
        annot=True, 
        cmap='coolwarm', 
        fmt=".2f", 
        linewidths=.5, 
        cbar_kws={"shrink": .8},
        annot_kws={"size": 10}
    )
    plt.title("Correlation Heatmap of Numerical Features", fontsize=14, fontweight='bold', pad=15)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "correlation_heatmap.png"), dpi=300)
    plt.close()

    # 3. Mileage vs Price
    plt.figure(figsize=(10, 6))
    sns.scatterplot(
        data=viz_df, 
        x='mileage', 
        y=viz_df['selling_price'] / 100000, 
        alpha=0.6, 
        color='#2ca02c',
        edgecolor='none'
    )
    # Fit trendline
    clean_mileage_df = viz_df.dropna(subset=['mileage', 'selling_price'])
    if not clean_mileage_df.empty:
        m, b = np.polyfit(clean_mileage_df['mileage'], clean_mileage_df['selling_price'] / 100000, 1)
        x_range = np.linspace(clean_mileage_df['mileage'].min(), clean_mileage_df['mileage'].max(), 100)
        plt.plot(x_range, m * x_range + b, color='#ff7f0e', linestyle='--', linewidth=2, label='Trend')
        plt.legend()
        
    plt.title("Mileage vs Selling Price", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Mileage (kmpl or km/kg)", fontsize=12)
    plt.ylabel("Selling Price (in Lakhs INR)", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "mileage_vs_price.png"), dpi=300)
    plt.close()

    # 4. Horsepower (Max Power) vs Price
    plt.figure(figsize=(10, 6))
    sns.scatterplot(
        data=viz_df, 
        x='max_power', 
        y=viz_df['selling_price'] / 100000, 
        alpha=0.6, 
        color='#9467bd',
        edgecolor='none'
    )
    # Fit trendline
    clean_power_df = viz_df.dropna(subset=['max_power', 'selling_price'])
    if not clean_power_df.empty:
        m, b = np.polyfit(clean_power_df['max_power'], clean_power_df['selling_price'] / 100000, 1)
        x_range = np.linspace(clean_power_df['max_power'].min(), clean_power_df['max_power'].max(), 100)
        plt.plot(x_range, m * x_range + b, color='#d62728', linestyle='--', linewidth=2, label='Trend')
        plt.legend()

    plt.title("Horsepower (Max Power) vs Selling Price", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Horsepower (bhp)", fontsize=12)
    plt.ylabel("Selling Price (in Lakhs INR)", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "horsepower_vs_price.png"), dpi=300)
    plt.close()

    # 5. Fuel Type vs Price
    plt.figure(figsize=(10, 6))
    sns.boxplot(
        data=viz_df, 
        x='fuel', 
        y=viz_df['selling_price'] / 100000, 
        palette='Set2'
    )
    plt.title("Fuel Type vs Selling Price", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Fuel Type", fontsize=12)
    plt.ylabel("Selling Price (in Lakhs INR)", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fuel_vs_price.png"), dpi=300)
    plt.close()

    print("All plots generated and saved successfully!")
