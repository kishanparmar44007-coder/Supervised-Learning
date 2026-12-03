"""Data loading helper. Uses data/house_price.csv if present, else a synthetic real-estate dataset."""
import os
import numpy as np
import pandas as pd

TARGET = "House_Price"

def make_synthetic(n=1500, seed=42):
    rng = np.random.default_rng(seed)
    size = rng.normal(1800, 600, n).clip(500, 5000)
    bedrooms = rng.integers(1, 6, n)
    bathrooms = (bedrooms * rng.uniform(0.5, 1.0, n)).round().clip(1, 5)
    location_score = rng.uniform(1, 10, n)
    dist_city = rng.uniform(1, 40, n)
    sale_year = rng.integers(2005, 2025, n)
    year_built = rng.integers(1950, 2020, n).clip(max=2024)
    age = sale_year - year_built
    age = age.clip(0)
    reno_year = np.where(rng.random(n) < 0.4, np.minimum(year_built + rng.integers(5, 40, n), sale_year), year_built)
    years_since_reno = sale_year - reno_year
    noise_feat = rng.normal(0, 1, n)  # irrelevant feature (lasso should drop it)
    price = (50 * size + 12000 * bedrooms + 9000 * bathrooms + 25000 * location_score
             - 2500 * dist_city - 900 * age - 700 * years_since_reno
             + 0.02 * size * location_score * 10 + 4000 * (sale_year - 2005)
             + rng.normal(0, 30000, n))
    df = pd.DataFrame(dict(Size_sqft=size, Bedrooms=bedrooms, Bathrooms=bathrooms,
                           Location_Score=location_score, Distance_to_City_km=dist_city,
                           Sale_Year=sale_year, Property_Age=age, Years_Since_Renovation=years_since_reno,
                           Noise_Feature=noise_feat, **{TARGET: price}))
    # inject a few missing values to show preprocessing
    for c in ["Size_sqft", "Location_Score"]:
        df.loc[rng.choice(n, 15, replace=False), c] = np.nan
    return df

def load_data():
    path = os.path.join(os.path.dirname(__file__), "data", "house_price.csv")
    if os.path.exists(path):
        return pd.read_csv(path), "custom CSV"
    return make_synthetic(), "synthetic"
