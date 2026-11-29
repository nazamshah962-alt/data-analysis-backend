import pandas as pd
import numpy as np
from pathlib import Path
from app.config import settings

def generate_sample_datasets():
    samples_dir = settings.DATA_PATH / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    
    np.random.seed(42)
    
    # 1. Telco Customer Churn & Spending Dataset
    n_cust = 850
    gender = np.random.choice(["Male", "Female"], size=n_cust)
    age = np.random.randint(18, 75, size=n_cust)
    tenure = np.random.randint(1, 72, size=n_cust)
    contract = np.random.choice(["Month-to-month", "One year", "Two year"], size=n_cust, p=[0.55, 0.25, 0.20])
    payment_method = np.random.choice(["Electronic check", "Mailed check", "Bank transfer", "Credit card"], size=n_cust)
    internet_service = np.random.choice(["DSL", "Fiber optic", "No"], size=n_cust, p=[0.4, 0.45, 0.15])
    monthly_charges = np.round(20.0 + (tenure * 0.4) + np.where(internet_service == "Fiber optic", 40.0, 15.0) + np.random.normal(0, 8, size=n_cust), 2)
    monthly_charges = np.clip(monthly_charges, 18.25, 120.0)
    total_charges = np.round(monthly_charges * tenure + np.random.normal(0, 25, size=n_cust), 2)
    support_tickets = np.random.poisson(lam=1.5, size=n_cust)
    satisfaction_score = np.random.choice([1, 2, 3, 4, 5], size=n_cust, p=[0.1, 0.15, 0.35, 0.25, 0.15])
    
    # Churn probability based on contract, monthly charges, support tickets
    churn_logit = -2.0 + (0.02 * monthly_charges) + (0.5 * support_tickets) - (0.05 * tenure) - (0.8 * (contract != "Month-to-month"))
    churn_prob = 1 / (1 + np.exp(-churn_logit))
    churn = np.where(np.random.rand(n_cust) < churn_prob, "Yes", "No")
    
    df_churn = pd.DataFrame({
        "CustomerID": [f"CUST-{1000 + i}" for i in range(n_cust)],
        "Gender": gender,
        "Age": age,
        "TenureMonths": tenure,
        "ContractType": contract,
        "PaymentMethod": payment_method,
        "InternetService": internet_service,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
        "TechSupportTickets": support_tickets,
        "SatisfactionScore": satisfaction_score,
        "Churn": churn
    })
    
    # Introduce a few realistic missing values and dirty data for cleaning demo
    missing_idx = np.random.choice(n_cust, size=28, replace=False)
    df_churn.loc[missing_idx[:15], "TotalCharges"] = np.nan
    df_churn.loc[missing_idx[15:], "PaymentMethod"] = np.nan
    
    # Add a couple duplicate rows for demo
    df_churn = pd.concat([df_churn, df_churn.iloc[[5, 12, 45]]], ignore_index=True)
    
    churn_path = samples_dir / "customer_churn_and_spending.csv"
    df_churn.to_csv(churn_path, index=False)
    
    # 2. Real Estate Housing Prices Dataset
    n_house = 650
    area_sqft = np.random.normal(2100, 650, size=n_house).astype(int)
    area_sqft = np.clip(area_sqft, 600, 4800)
    bedrooms = np.random.choice([1, 2, 3, 4, 5], size=n_house, p=[0.05, 0.25, 0.45, 0.20, 0.05])
    bathrooms = np.round(np.clip(bedrooms * 0.75 + np.random.normal(0, 0.4, size=n_house), 1, 4), 1)
    location = np.random.choice(["Downtown", "Suburban", "Uptown", "Rural"], size=n_house, p=[0.3, 0.4, 0.2, 0.1])
    year_built = np.random.randint(1975, 2024, size=n_house)
    garage_cars = np.random.choice([0, 1, 2, 3], size=n_house, p=[0.1, 0.35, 0.45, 0.1])
    walkability_score = np.random.randint(30, 99, size=n_house)
    
    loc_multiplier = {"Downtown": 1.5, "Suburban": 1.15, "Uptown": 1.35, "Rural": 0.8}
    price = (area_sqft * 165) + (bedrooms * 22000) + (bathrooms * 18000) + ((year_built - 1970) * 1200) + (garage_cars * 15000)
    price = price * [loc_multiplier[loc] for loc in location] + np.random.normal(0, 25000, size=n_house)
    price = np.round(price, -2)
    
    df_house = pd.DataFrame({
        "PropertyID": [f"PROP-{2000 + i}" for i in range(n_house)],
        "SquareFootage": area_sqft,
        "Bedrooms": bedrooms,
        "Bathrooms": bathrooms,
        "LocationZone": location,
        "YearBuilt": year_built,
        "GarageCapacity": garage_cars,
        "WalkabilityIndex": walkability_score,
        "ListingPrice": price
    })
    
    # Introduce small missingness
    df_house.loc[np.random.choice(n_house, 18), "SquareFootage"] = np.nan
    house_path = samples_dir / "real_estate_housing_prices.csv"
    df_house.to_csv(house_path, index=False)
    
    # 3. Medical Diagnostic & Heart Health Dataset
    n_med = 500
    m_age = np.random.randint(28, 80, size=n_med)
    m_sex = np.random.choice(["Male", "Female"], size=n_med)
    resting_bp = np.random.normal(130, 18, size=n_med).astype(int)
    cholesterol = np.random.normal(245, 48, size=n_med).astype(int)
    fasting_bs = np.random.choice([0, 1], size=n_med, p=[0.82, 0.18]) # > 120 mg/dl
    max_heart_rate = np.clip(210 - (m_age * 0.9) + np.random.normal(0, 12, size=n_med), 70, 205).astype(int)
    chest_pain_type = np.random.choice(["Typical Angina", "Atypical Angina", "Non-anginal Pain", "Asymptomatic"], size=n_med)
    exercise_angina = np.random.choice(["Yes", "No"], size=n_med, p=[0.35, 0.65])
    
    risk_score = (m_age * 0.04) + (resting_bp * 0.02) + (cholesterol * 0.008) - (max_heart_rate * 0.03) + np.where(exercise_angina == "Yes", 1.2, 0)
    p_disease = 1 / (1 + np.exp(-(risk_score - 2.5)))
    heart_disease = np.where(np.random.rand(n_med) < p_disease, 1, 0)
    
    df_med = pd.DataFrame({
        "PatientID": [f"PAT-{5000 + i}" for i in range(n_med)],
        "Age": m_age,
        "Gender": m_sex,
        "RestingBP": resting_bp,
        "Cholesterol": cholesterol,
        "FastingBloodSugarOver120": fasting_bs,
        "MaxHeartRate": max_heart_rate,
        "ChestPainType": chest_pain_type,
        "ExerciseInducedAngina": exercise_angina,
        "HeartDisease": heart_disease
    })
    med_path = samples_dir / "cardiovascular_disease_clinical.csv"
    df_med.to_csv(med_path, index=False)
    
    return {
        "customer_churn": str(churn_path),
        "real_estate": str(house_path),
        "cardiovascular": str(med_path)
    }

if __name__ == "__main__":
    generate_sample_datasets()
    print("Sample datasets generated successfully!")
