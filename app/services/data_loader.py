import os
import uuid
import json
import io
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Optional, Tuple
import pandas as pd
import numpy as np

from app.config import settings
from app.database import get_connection

def detect_column_type(series: pd.Series) -> str:
    """Detect scientific data type for a pandas Series."""
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    elif pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    elif pd.api.types.is_numeric_dtype(series):
        unique_count = series.nunique()
        # If discrete integers with very few unique values, could be treated as discrete
        if pd.api.types.is_integer_dtype(series) and unique_count <= 2:
            return "boolean" if set(series.dropna().unique()).issubset({0, 1}) else "integer"
        elif pd.api.types.is_integer_dtype(series):
            return "integer"
        else:
            return "float"
    else:
        # Check if can be parsed as datetime
        non_null = series.dropna().astype(str)
        if len(non_null) > 0 and len(non_null) < 200:
            try:
                pd.to_datetime(non_null, errors='raise')
                return "datetime"
            except (ValueError, TypeError):
                pass
        
        # Categorical vs Text
        unique_ratio = series.nunique() / max(len(series), 1)
        if series.nunique() < 50 or unique_ratio < 0.2:
            return "categorical"
        return "text"

def get_column_summaries(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Generate detailed column metadata and basic distribution metrics."""
    summaries = []
    total_rows = len(df)
    
    for col in df.columns:
        series = df[col]
        col_type = detect_column_type(series)
        null_count = int(series.isna().sum())
        null_pct = round((null_count / max(total_rows, 1)) * 100, 2)
        unique_count = int(series.nunique())
        
        summary: Dict[str, Any] = {
            "name": str(col),
            "type": col_type,
            "pandas_dtype": str(series.dtype),
            "null_count": null_count,
            "null_percentage": null_pct,
            "unique_count": unique_count,
            "sample_values": [None if pd.isna(v) else (v.item() if hasattr(v, 'item') else str(v)) 
                               for v in series.dropna().head(5).tolist()]
        }
        
        if pd.api.types.is_numeric_dtype(series) and col_type in ("integer", "float"):
            clean_s = series.dropna()
            if not clean_s.empty:
                summary.update({
                    "min": float(clean_s.min()),
                    "max": float(clean_s.max()),
                    "mean": float(round(clean_s.mean(), 3)),
                    "median": float(round(clean_s.median(), 3)),
                    "std": float(round(clean_s.std(), 3)) if len(clean_s) > 1 else 0.0,
                    "q25": float(round(clean_s.quantile(0.25), 3)),
                    "q75": float(round(clean_s.quantile(0.75), 3)),
                })
        elif col_type in ("categorical", "text", "boolean"):
            top_counts = series.value_counts(dropna=True).head(5).to_dict()
            summary["top_categories"] = {str(k): int(v) for k, v in top_counts.items()}
            
        summaries.append(summary)
        
    return summaries

def load_file_to_dataframe(file_path: str, file_format: str, sheet_name: Optional[str] = None) -> pd.DataFrame:
    """Safely loads file into Pandas dataframe with automatic delimiter and encoding fallback."""
    file_format = file_format.lower().strip('.')
    
    if file_format in ('csv', 'txt'):
        last_err = None
        for enc in ('utf-8-sig', 'utf-8', 'cp1252', 'latin1'):
            if file_format == 'csv':
                try:
                    df = pd.read_csv(file_path, encoding=enc)
                    if len(df.columns) > 1 or not df.empty:
                        return df
                except Exception as e:
                    last_err = e
            try:
                df = pd.read_csv(file_path, sep=None, engine='python', encoding=enc)
                return df
            except Exception as e:
                last_err = e
        raise ValueError(f"Could not parse {file_format.upper()} file: {last_err}")
    elif file_format in ('xlsx', 'xls'):
        if sheet_name:
            df = pd.read_excel(file_path, sheet_name=sheet_name)
        else:
            df = pd.read_excel(file_path)
    elif file_format == 'parquet':
        df = pd.read_parquet(file_path)
    elif file_format == 'json':
        try:
            df = pd.read_json(file_path, orient='records')
        except Exception:
            df = pd.read_json(file_path)
    else:
        raise ValueError(f"Unsupported file format: {file_format}")
        
    return df

def save_dataframe_version(dataset_id: str, version_number: int, df: pd.DataFrame, 
                           transformation_summary: str = "Initial upload",
                           operation_details: Optional[Dict] = None) -> Tuple[str, str]:
    """Saves dataframe as versioned parquet file for fast I/O and lossless typing."""
    version_id = f"ver_{uuid.uuid4().hex[:12]}"
    filename = f"{dataset_id}_v{version_number}.parquet"
    target_path = settings.STORAGE_PATH / "datasets" / filename
    
    # Store parquet
    df.to_parquet(target_path, index=False)
    
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
    INSERT INTO dataset_versions (id, dataset_id, version_number, file_path, transformation_summary, operation_details, row_count, column_count, created_at)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        version_id,
        dataset_id,
        version_number,
        str(target_path),
        transformation_summary,
        json.dumps(operation_details or {}),
        len(df),
        len(df.columns),
        datetime.utcnow().isoformat()
    ))
    
    # Update current version in datasets table
    cursor.execute("UPDATE datasets SET current_version_id = ?, row_count = ?, column_count = ? WHERE id = ?",
                   (version_id, len(df), len(df.columns), dataset_id))
    conn.commit()
    conn.close()
    
    return version_id, str(target_path)

def create_dataset_from_df(name: str, file_format: str, file_size: int, df: pd.DataFrame, project_name: Optional[str] = None) -> Dict[str, Any]:
    """Creates a new project and initial immutable dataset version."""
    dataset_id = f"ds_{uuid.uuid4().hex[:12]}"
    project_id = f"proj_{uuid.uuid4().hex[:8]}"
    project_name = project_name or f"Project: {name}"
    
    cols_meta = get_column_summaries(df)
    now = datetime.utcnow().isoformat()
    
    # Initial version 0
    version_id, file_path = save_dataframe_version(
        dataset_id=dataset_id,
        version_number=0,
        df=df,
        transformation_summary="Initial Raw Upload",
        operation_details={"type": "raw_upload", "original_shape": list(df.shape)}
    )
    
    conn = get_connection()
    cursor = conn.cursor()
    
    # Insert project
    cursor.execute("""
    INSERT INTO projects (id, name, description, created_at, updated_at, active_dataset_id)
    VALUES (?, ?, ?, ?, ?, ?)
    """, (project_id, project_name, f"Dataset analysis for {name}", now, now, dataset_id))
    
    # Insert dataset
    cursor.execute("""
    INSERT INTO datasets (id, project_id, name, file_path, file_format, file_size, row_count, column_count, columns_meta, created_at, current_version_id)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        dataset_id,
        project_id,
        name,
        file_path,
        file_format,
        file_size,
        len(df),
        len(df.columns),
        json.dumps(cols_meta),
        now,
        version_id
    ))
    conn.commit()
    conn.close()
    
    return {
        "dataset_id": dataset_id,
        "project_id": project_id,
        "project_name": project_name,
        "dataset_name": name,
        "version_id": version_id,
        "version_number": 0,
        "row_count": len(df),
        "column_count": len(df.columns),
        "columns": cols_meta,
        "memory_usage_bytes": int(df.memory_usage(deep=True).sum()),
        "created_at": now
    }

def get_dataset_df(dataset_id: str, version_id: Optional[str] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Fetches dataframe for a dataset and specific version (or active version)."""
    conn = get_connection()
    cursor = conn.cursor()
    
    cursor.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,))
    ds_row = cursor.fetchone()
    if not ds_row:
        conn.close()
        raise ValueError(f"Dataset {dataset_id} not found")
        
    v_id = version_id or ds_row["current_version_id"]
    cursor.execute("SELECT * FROM dataset_versions WHERE id = ?", (v_id,))
    ver_row = cursor.fetchone()
    conn.close()
    
    if not ver_row:
        raise ValueError(f"Version {v_id} not found for dataset {dataset_id}")
        
    df = pd.read_parquet(ver_row["file_path"])
    metadata = {
        "dataset_id": dataset_id,
        "dataset_name": ds_row["name"],
        "project_id": ds_row["project_id"],
        "current_version_id": ver_row["id"],
        "version_number": ver_row["version_number"],
        "transformation_summary": ver_row["transformation_summary"],
        "total_rows": len(df),
        "total_columns": len(df.columns)
    }
    return df, metadata

def get_dataset_versions_list(dataset_id: str) -> List[Dict[str, Any]]:
    """List all versions of a dataset in chronological order."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM dataset_versions WHERE dataset_id = ? ORDER BY version_number ASC", (dataset_id,))
    rows = cursor.fetchall()
    conn.close()
    return [
        {
            "id": row["id"],
            "version_number": row["version_number"],
            "transformation_summary": row["transformation_summary"],
            "operation_details": json.loads(row["operation_details"]) if row["operation_details"] else {},
            "row_count": row["row_count"],
            "column_count": row["column_count"],
            "created_at": row["created_at"]
        }
        for row in rows
    ]

def restore_version(dataset_id: str, version_id: str) -> Dict[str, Any]:
    """Switches active dataset version to an existing version."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM dataset_versions WHERE id = ? AND dataset_id = ?", (version_id, dataset_id))
    ver = cursor.fetchone()
    if not ver:
        conn.close()
        raise ValueError("Target version not found")
        
    cursor.execute("UPDATE datasets SET current_version_id = ?, row_count = ?, column_count = ? WHERE id = ?",
                   (version_id, ver["row_count"], ver["column_count"], dataset_id))
    conn.commit()
    conn.close()
    
    return {
        "dataset_id": dataset_id,
        "active_version_id": version_id,
        "version_number": ver["version_number"],
        "row_count": ver["row_count"],
        "column_count": ver["column_count"]
    }
