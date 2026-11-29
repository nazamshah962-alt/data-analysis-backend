from typing import List, Dict, Any, Optional
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.services.data_loader import get_dataset_df, save_dataframe_version
from app.services.feature_engineering_service import (
    apply_feature_transformation, run_feature_selection
)

router = APIRouter(prefix="", tags=["Feature Engineering"])

class TransformRequest(BaseModel):
    transformation_type: str
    columns: List[str]
    parameters: Optional[Dict[str, Any]] = None

class FeatureSelectRequest(BaseModel):
    target_column: str
    method: str = "kbest" # "kbest", "mutual_info", "variance", "correlation"
    k: int = 8
    task_type: str = "classification"

@router.post("/{dataset_id}/transform")
def transform_features(dataset_id: str, req: TransformRequest):
    """Executes feature engineering and saves as a new dataset version."""
    try:
        df, meta = get_dataset_df(dataset_id)
        df_new, transform_meta = apply_feature_transformation(
            df=df,
            transformation_type=req.transformation_type,
            columns=req.columns,
            parameters=req.parameters
        )
        
        # Save as a new version
        new_ver_num = meta["version_number"] + 1
        summary = f"Feature Engineering: {req.transformation_type.replace('_', ' ').title()}"
        ver_id, file_path = save_dataframe_version(
            dataset_id=dataset_id,
            version_number=new_ver_num,
            df=df_new,
            transformation_summary=summary,
            operation_details=transform_meta
        )
        
        return {
            "success": True,
            "version_id": ver_id,
            "version_number": new_ver_num,
            "transformation": transform_meta,
            "total_columns": len(df_new.columns),
            "total_rows": len(df_new)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/{dataset_id}/select")
def select_features(dataset_id: str, req: FeatureSelectRequest):
    """Computes statistical feature rankings using mutual information, variance, or univariate tests."""
    try:
        df, meta = get_dataset_df(dataset_id)
        result = run_feature_selection(
            df=df,
            target_column=req.target_column,
            method=req.method,
            k=req.k,
            task_type=req.task_type
        )
        return {"success": True, "result": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
