from typing import Optional, List
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel
import pandas as pd
import numpy as np

from app.services.data_loader import (
    get_dataset_df, get_column_summaries, get_dataset_versions_list, restore_version
)
from app.services.data_quality import compute_data_quality

router = APIRouter(prefix="", tags=["Datasets"])

class RestoreVersionRequest(BaseModel):
    version_id: str

@router.get("/{dataset_id}/preview")
def get_dataset_preview(
    dataset_id: str,
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=5, le=100),
    sort_by: Optional[str] = Query(None),
    sort_order: str = Query("asc", pattern="^(asc|desc)$"),
    search: Optional[str] = Query(None),
    version_id: Optional[str] = Query(None)
):
    """Provides high-performance paginated tabular data preview with search, sorting and missing value flags."""
    try:
        df, meta = get_dataset_df(dataset_id, version_id)
        
        # 1. Global text search across string columns
        if search and search.strip():
            query_str = search.strip().lower()
            mask = pd.Series(False, index=df.index)
            for c in df.columns:
                mask = mask | df[c].astype(str).str.lower().str.contains(query_str, na=False)
            df = df[mask]
            
        total_filtered_rows = len(df)
        
        # 2. Sorting
        if sort_by and sort_by in df.columns:
            ascending = (sort_order == "asc")
            df = df.sort_values(by=sort_by, ascending=ascending)
            
        # 3. Pagination
        start_idx = (page - 1) * page_size
        end_idx = start_idx + page_size
        page_df = df.iloc[start_idx:end_idx]
        
        # Duplicate rows detection on this page
        dup_mask = page_df.duplicated(keep=False).tolist()
        
        # Prepare records with null values converted to None for clean JSON serialization
        records = []
        for idx, (_, row) in enumerate(page_df.iterrows()):
            row_dict = {}
            for col in df.columns:
                val = row[col]
                row_dict[col] = None if pd.isna(val) else (val.item() if hasattr(val, 'item') else val)
            row_dict["__is_duplicate"] = dup_mask[idx]
            records.append(row_dict)
            
        cols_meta = get_column_summaries(df)
        
        # Memory usage
        mem_bytes = int(df.memory_usage(deep=True).sum())
        
        return {
            "metadata": meta,
            "pagination": {
                "page": page,
                "page_size": page_size,
                "total_rows": total_filtered_rows,
                "total_pages": int(np.ceil(total_filtered_rows / max(page_size, 1)))
            },
            "columns": cols_meta,
            "memory_usage_kb": round(mem_bytes / 1024, 1),
            "rows": records
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/{dataset_id}/overview")
def get_dataset_overview(dataset_id: str, version_id: Optional[str] = None):
    """Provides complete scientific descriptive overview across all columns."""
    try:
        df, meta = get_dataset_df(dataset_id, version_id)
        cols_meta = get_column_summaries(df)
        
        # Column counts by type
        type_counts = {}
        for c in cols_meta:
            t = c["type"]
            type_counts[t] = type_counts.get(t, 0) + 1
            
        mem_bytes = int(df.memory_usage(deep=True).sum())
        
        return {
            "metadata": meta,
            "total_rows": len(df),
            "total_columns": len(df.columns),
            "column_type_breakdown": type_counts,
            "memory_usage_bytes": mem_bytes,
            "memory_usage_formatted": f"{round(mem_bytes / (1024 * 1024), 2)} MB" if mem_bytes > 1024*1024 else f"{round(mem_bytes / 1024, 1)} KB",
            "columns": cols_meta
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/{dataset_id}/columns")
def get_dataset_columns(dataset_id: str, version_id: Optional[str] = None):
    """Returns concise list of column names and detected data types."""
    try:
        df, meta = get_dataset_df(dataset_id, version_id)
        cols_meta = get_column_summaries(df)
        return {"columns": cols_meta}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/{dataset_id}/quality")
def get_dataset_quality(dataset_id: str, version_id: Optional[str] = None):
    """Computes comprehensive Data Quality Score (0-100) and issue diagnostics."""
    try:
        df, meta = get_dataset_df(dataset_id, version_id)
        quality = compute_data_quality(df)
        return {"metadata": meta, "quality": quality}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/{dataset_id}/versions")
def get_dataset_versions(dataset_id: str):
    """Lists chronological snapshots and versions of the dataset."""
    try:
        versions = get_dataset_versions_list(dataset_id)
        return {"versions": versions}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/{dataset_id}/restore")
def restore_dataset_version(dataset_id: str, req: RestoreVersionRequest):
    """Rolls back or sets active dataset version to an existing version snapshot."""
    try:
        result = restore_version(dataset_id, req.version_id)
        return {"success": True, "data": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
