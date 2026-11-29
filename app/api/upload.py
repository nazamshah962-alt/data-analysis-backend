import os
import shutil
from pathlib import Path
from typing import Optional
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from pydantic import BaseModel

from app.config import settings
from app.services.data_loader import load_file_to_dataframe, create_dataset_from_df
from app.services.sample_generator import generate_sample_datasets

router = APIRouter(prefix="", tags=["Upload"])

class SampleLoadRequest(BaseModel):
    sample_key: str # "customer_churn", "real_estate", "cardiovascular"

@router.post("/upload")
async def upload_file(
    file: UploadFile = File(...),
    sheet_name: Optional[str] = Form(None),
    project_name: Optional[str] = Form(None)
):
    """Handles raw tabular dataset upload (CSV, Excel, JSON, Parquet, TXT)."""
    filename = file.filename or "uploaded_dataset"
    suffix = Path(filename).suffix.lower()
    
    if suffix not in ('.csv', '.xlsx', '.xls', '.json', '.parquet', '.txt'):
        raise HTTPException(status_code=400, detail=f"Unsupported file format '{suffix}'. Supported formats: .csv, .xlsx, .xls, .json, .parquet, .txt")
        
    temp_path = settings.STORAGE_PATH / f"temp_{filename}"
    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        file_size = os.path.getsize(temp_path)
        if file_size > settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024:
            raise HTTPException(status_code=400, detail=f"File exceeds maximum allowed size of {settings.MAX_UPLOAD_SIZE_MB}MB")
            
        df = load_file_to_dataframe(str(temp_path), suffix, sheet_name=sheet_name)
        if df.empty:
            raise HTTPException(status_code=400, detail="The uploaded file contains no data rows.")
            
        result = create_dataset_from_df(
            name=filename,
            file_format=suffix.strip('.'),
            file_size=file_size,
            df=df,
            project_name=project_name
        )
        return {"success": True, "data": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Dataset processing error: {str(e)}")
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

@router.get("/samples")
def get_sample_datasets():
    """Lists pre-packaged high-quality sample datasets."""
    samples_dir = settings.DATA_PATH / "samples"
    if not (samples_dir / "customer_churn_and_spending.csv").exists():
        generate_sample_datasets()
        
    return {
        "samples": [
            {
                "key": "customer_churn",
                "name": "Telco Customer Churn & Spending",
                "description": "850 customer records with churn labels, monthly charges, contract types, and support tickets. Excellent for classification, regression, and hypothesis testing.",
                "format": "csv",
                "rows": 853,
                "columns": 12,
                "use_cases": ["Binary Classification (Churn)", "Regression (TotalCharges)", "T-tests & ANOVA"]
            },
            {
                "key": "real_estate",
                "name": "Real Estate Housing Valuation",
                "description": "650 residential housing properties with square footage, location zones, bedrooms, and listing prices.",
                "format": "csv",
                "rows": 650,
                "columns": 9,
                "use_cases": ["Regression (ListingPrice)", "Correlation Analysis", "Feature Selection"]
            },
            {
                "key": "cardiovascular",
                "name": "Cardiovascular Disease Clinical Study",
                "description": "500 patient records containing resting blood pressure, cholesterol, chest pain, and heart disease diagnosis.",
                "format": "csv",
                "rows": 500,
                "columns": 10,
                "use_cases": ["Medical Classification", "Chi-Square Independence", "Mann-Whitney U"]
            }
        ]
    }

@router.post("/load-sample")
def load_sample_dataset(req: SampleLoadRequest):
    """Instantly loads a chosen sample dataset into a new project."""
    samples_dir = settings.DATA_PATH / "samples"
    mapping = {
        "customer_churn": (samples_dir / "customer_churn_and_spending.csv", "Customer Churn & Spending", "Telco Customer Intelligence"),
        "real_estate": (samples_dir / "real_estate_housing_prices.csv", "Real Estate Housing Valuation", "Housing Market Analysis"),
        "cardiovascular": (samples_dir / "cardiovascular_disease_clinical.csv", "Cardiovascular Disease Clinical", "Heart Disease Clinical Diagnosis")
    }
    
    if req.sample_key not in mapping:
        raise HTTPException(status_code=404, detail="Requested sample dataset key not found")
        
    path, name, proj = mapping[req.sample_key]
    if not path.exists():
        generate_sample_datasets()
        
    df = load_file_to_dataframe(str(path), "csv")
    file_size = os.path.getsize(path)
    result = create_dataset_from_df(
        name=name,
        file_format="csv",
        file_size=file_size,
        df=df,
        project_name=proj
    )
    return {"success": True, "data": result}
