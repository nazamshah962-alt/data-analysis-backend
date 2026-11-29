from typing import Dict, Any, List, Optional
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.services.data_cleaner import (
    preview_clean_operation, apply_clean_operation, get_cleaning_history
)
from app.services.data_loader import get_dataset_versions_list, restore_version

router = APIRouter(prefix="", tags=["Data Cleaning"])

class CleanPreviewRequest(BaseModel):
    operation: str
    params: Dict[str, Any]

class CleanApplyRequest(BaseModel):
    operation: str
    params: Dict[str, Any]
    summary: Optional[str] = None

@router.post("/{dataset_id}/clean/preview")
def preview_clean(dataset_id: str, req: CleanPreviewRequest):
    """Generates before vs after comparison without altering saved dataset."""
    try:
        preview = preview_clean_operation(dataset_id, req.operation, req.params)
        return {"success": True, "preview": preview}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/{dataset_id}/clean")
def apply_clean(dataset_id: str, req: CleanApplyRequest):
    """Executes cleaning transformation on dataset and commits a new immutable version."""
    try:
        summary = req.summary or f"Applied {req.operation.replace('_', ' ').title()}"
        result = apply_clean_operation(dataset_id, req.operation, req.params, summary)
        return {"success": True, "data": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/{dataset_id}/cleaning-history")
def get_history(dataset_id: str):
    """Retrieves full audit log of all cleaning operations executed."""
    try:
        history = get_cleaning_history(dataset_id)
        return {"history": history}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/{dataset_id}/undo")
def undo_cleaning_step(dataset_id: str):
    """Reverts to the immediate prior version in the transformation history."""
    try:
        versions = get_dataset_versions_list(dataset_id)
        if len(versions) <= 1:
            raise HTTPException(status_code=400, detail="Already at initial raw version (Version 0). Cannot undo further.")
            
        # Target second to last version
        target_version = versions[-2]
        result = restore_version(dataset_id, target_version["id"])
        return {"success": True, "message": f"Successfully reverted to Version {target_version['version_number']}", "data": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
