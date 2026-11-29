from typing import Optional
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel
import pandas as pd

from app.services.data_loader import get_dataset_df
from app.services.eda_service import (
    calculate_univariate_numerical,
    calculate_univariate_categorical,
    calculate_bivariate,
    calculate_correlation_matrix,
    calculate_multivariate_pca
)

router = APIRouter(prefix="", tags=["EDA"])

class BivariateRequest(BaseModel):
    col_x: str
    col_y: str

@router.get("/{dataset_id}/univariate")
def get_univariate(dataset_id: str, column: str, bins: int = Query(15, ge=5, le=50)):
    """Computes univariate distributions, histograms, KDE and boxplots."""
    try:
        df, meta = get_dataset_df(dataset_id)
        if column not in df.columns:
            raise HTTPException(status_code=404, detail=f"Column '{column}' not found")
            
        series = df[column]
        if pd.api.types.is_numeric_dtype(series):
            res = calculate_univariate_numerical(series, bins=bins)
            res["type"] = "numerical"
        else:
            res = calculate_univariate_categorical(series)
            res["type"] = "categorical"
            
        res["column_name"] = column
        return res
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/{dataset_id}/bivariate")
def get_bivariate(dataset_id: str, req: BivariateRequest):
    """Computes relationship between any two numerical or categorical columns."""
    try:
        df, meta = get_dataset_df(dataset_id)
        res = calculate_bivariate(df, req.col_x, req.col_y)
        return res
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/{dataset_id}/correlation")
def get_correlation(dataset_id: str, method: str = Query("pearson", pattern="^(pearson|spearman|kendall)$")):
    """Computes correlation matrix and p-value significance across all numerical columns."""
    try:
        df, meta = get_dataset_df(dataset_id)
        res = calculate_correlation_matrix(df, method=method)
        return res
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/{dataset_id}/multivariate")
def get_multivariate(dataset_id: str, n_components: int = Query(2, ge=2, le=3)):
    """Generates 2D PCA projection of high dimensional numerical data."""
    try:
        df, meta = get_dataset_df(dataset_id)
        res = calculate_multivariate_pca(df, n_components=n_components)
        return res
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
