from typing import Dict, Any, List, Optional, Tuple
import pandas as pd
import numpy as np
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, PowerTransformer

from app.services.data_loader import get_dataset_df, save_dataframe_version
from app.database import get_connection
import json
import uuid
from datetime import datetime

def execute_cleaning_logic(df: pd.DataFrame, operation: str, params: Dict[str, Any]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Applies a specific data transformation on a copy of dataframe and returns modified df + execution stats."""
    df_clean = df.copy()
    stats: Dict[str, Any] = {"operation": operation, "original_shape": list(df.shape)}
    
    # ------------------ A. MISSING VALUES ------------------
    if operation == "drop_missing_rows":
        columns = params.get("columns", [])
        if columns:
            valid_cols = [c for c in columns if c in df_clean.columns]
            rows_before = len(df_clean)
            df_clean = df_clean.dropna(subset=valid_cols)
            stats["rows_dropped"] = rows_before - len(df_clean)
        else:
            rows_before = len(df_clean)
            df_clean = df_clean.dropna()
            stats["rows_dropped"] = rows_before - len(df_clean)
            
    elif operation == "drop_columns":
        columns = params.get("columns", [])
        valid_cols = [c for c in columns if c in df_clean.columns]
        df_clean = df_clean.drop(columns=valid_cols)
        stats["columns_dropped"] = valid_cols
        
    elif operation == "impute_mean":
        columns = params.get("columns", [])
        valid_cols = [c for c in columns if c in df_clean.columns and pd.api.types.is_numeric_dtype(df_clean[c])]
        imputed_counts = {}
        for c in valid_cols:
            mean_val = df_clean[c].mean()
            cnt = int(df_clean[c].isna().sum())
            df_clean[c] = df_clean[c].fillna(mean_val)
            imputed_counts[c] = {"count": cnt, "mean": round(float(mean_val), 3)}
        stats["imputed"] = imputed_counts
        
    elif operation == "impute_median":
        columns = params.get("columns", [])
        valid_cols = [c for c in columns if c in df_clean.columns and pd.api.types.is_numeric_dtype(df_clean[c])]
        imputed_counts = {}
        for c in valid_cols:
            med_val = df_clean[c].median()
            cnt = int(df_clean[c].isna().sum())
            df_clean[c] = df_clean[c].fillna(med_val)
            imputed_counts[c] = {"count": cnt, "median": round(float(med_val), 3)}
        stats["imputed"] = imputed_counts
        
    elif operation == "impute_mode":
        columns = params.get("columns", [])
        valid_cols = [c for c in columns if c in df_clean.columns]
        imputed_counts = {}
        for c in valid_cols:
            mode_s = df_clean[c].mode()
            mode_val = mode_s.iloc[0] if not mode_s.empty else "Unknown"
            cnt = int(df_clean[c].isna().sum())
            df_clean[c] = df_clean[c].fillna(mode_val)
            imputed_counts[c] = {"count": cnt, "mode": str(mode_val)}
        stats["imputed"] = imputed_counts
        
    elif operation == "impute_constant":
        columns = params.get("columns", [])
        constant_val = params.get("value", "")
        valid_cols = [c for c in columns if c in df_clean.columns]
        for c in valid_cols:
            if pd.api.types.is_numeric_dtype(df_clean[c]):
                try:
                    c_num = float(constant_val)
                    df_clean[c] = df_clean[c].fillna(c_num)
                except ValueError:
                    df_clean[c] = df_clean[c].fillna(constant_val)
            else:
                df_clean[c] = df_clean[c].fillna(constant_val)
        stats["constant_value"] = constant_val
        
    elif operation in ("ffill", "bfill"):
        columns = params.get("columns", [])
        valid_cols = [c for c in columns if c in df_clean.columns] if columns else list(df_clean.columns)
        if operation == "ffill":
            df_clean[valid_cols] = df_clean[valid_cols].ffill()
        else:
            df_clean[valid_cols] = df_clean[valid_cols].bfill()
            
    elif operation == "knn_impute":
        columns = params.get("columns", [])
        n_neighbors = int(params.get("n_neighbors", 5))
        valid_cols = [c for c in columns if c in df_clean.columns and pd.api.types.is_numeric_dtype(df_clean[c])]
        if valid_cols:
            imputer = KNNImputer(n_neighbors=n_neighbors)
            df_clean[valid_cols] = imputer.fit_transform(df_clean[valid_cols])
            stats["knn_columns"] = valid_cols
            stats["n_neighbors"] = n_neighbors
            
    # ------------------ B. DUPLICATES ------------------
    elif operation == "drop_duplicates":
        subset = params.get("columns", None)
        keep = params.get("keep", "first") # "first", "last", False
        valid_subset = [c for c in subset if c in df_clean.columns] if subset else None
        before = len(df_clean)
        df_clean = df_clean.drop_duplicates(subset=valid_subset, keep=keep)
        stats["duplicates_removed"] = before - len(df_clean)
        
    # ------------------ C. OUTLIERS ------------------
    elif operation == "iqr_outliers":
        columns = params.get("columns", [])
        method = params.get("action", "cap") # "cap" or "remove"
        valid_cols = [c for c in columns if c in df_clean.columns and pd.api.types.is_numeric_dtype(df_clean[c])]
        outlier_counts = {}
        rows_to_keep = pd.Series(True, index=df_clean.index)
        
        for c in valid_cols:
            q25 = df_clean[c].quantile(0.25)
            q75 = df_clean[c].quantile(0.75)
            iqr = q75 - q25
            lower = q25 - 1.5 * iqr
            upper = q75 + 1.5 * iqr
            
            cnt = int(((df_clean[c] < lower) | (df_clean[c] > upper)).sum())
            outlier_counts[c] = cnt
            if method == "cap":
                df_clean[c] = df_clean[c].clip(lower=lower, upper=upper)
            elif method == "remove":
                rows_to_keep = rows_to_keep & (df_clean[c] >= lower) & (df_clean[c] <= upper)
                
        if method == "remove":
            before = len(df_clean)
            df_clean = df_clean[rows_to_keep]
            stats["rows_removed"] = before - len(df_clean)
        stats["outlier_counts"] = outlier_counts
        stats["method"] = method
        
    elif operation == "zscore_outliers":
        columns = params.get("columns", [])
        threshold = float(params.get("threshold", 3.0))
        method = params.get("action", "cap") # "cap" or "remove"
        valid_cols = [c for c in columns if c in df_clean.columns and pd.api.types.is_numeric_dtype(df_clean[c])]
        rows_to_keep = pd.Series(True, index=df_clean.index)
        
        for c in valid_cols:
            mean = df_clean[c].mean()
            std = df_clean[c].std()
            if std > 0:
                lower = mean - threshold * std
                upper = mean + threshold * std
                if method == "cap":
                    df_clean[c] = df_clean[c].clip(lower=lower, upper=upper)
                else:
                    rows_to_keep = rows_to_keep & (df_clean[c] >= lower) & (df_clean[c] <= upper)
                    
        if method == "remove":
            before = len(df_clean)
            df_clean = df_clean[rows_to_keep]
            stats["rows_removed"] = before - len(df_clean)
        stats["threshold"] = threshold
        
    # ------------------ D. TYPE CONVERSION ------------------
    elif operation == "convert_type":
        column = params.get("column")
        target_type = params.get("target_type")
        if column in df_clean.columns:
            if target_type == "numeric":
                df_clean[column] = pd.to_numeric(df_clean[column], errors='coerce')
            elif target_type == "categorical":
                df_clean[column] = df_clean[column].astype(str)
            elif target_type == "datetime":
                df_clean[column] = pd.to_datetime(df_clean[column], errors='coerce')
                # Optional feature extraction
                if params.get("extract_features", False):
                    dt = df_clean[column].dt
                    df_clean[f"{column}_year"] = dt.year
                    df_clean[f"{column}_month"] = dt.month
                    df_clean[f"{column}_day"] = dt.day
                    df_clean[f"{column}_dayofweek"] = dt.dayofweek
            elif target_type == "boolean":
                # Map common strings
                truthy = {"true", "1", "yes", "y", "t"}
                df_clean[column] = df_clean[column].astype(str).str.lower().isin(truthy)
                
    # ------------------ E. CATEGORICAL CLEANING ------------------
    elif operation == "clean_text":
        columns = params.get("columns", [])
        casing = params.get("casing", "none") # "lower", "upper", "title", "none"
        strip_spaces = params.get("strip_spaces", True)
        valid_cols = [c for c in columns if c in df_clean.columns]
        
        for c in valid_cols:
            s = df_clean[c].astype(str)
            if strip_spaces:
                s = s.str.strip()
            if casing == "lower":
                s = s.str.lower()
            elif casing == "upper":
                s = s.str.upper()
            elif casing == "title":
                s = s.str.title()
            df_clean[c] = s
            
    elif operation == "replace_categories":
        column = params.get("column")
        mapping = params.get("mapping", {})
        if column in df_clean.columns and mapping:
            df_clean[column] = df_clean[column].replace(mapping)
            
    elif operation == "merge_rare_categories":
        column = params.get("column")
        min_freq = float(params.get("min_frequency", 0.05)) # percentage
        replace_with = params.get("replace_with", "Other")
        if column in df_clean.columns:
            freqs = df_clean[column].value_counts(normalize=True)
            rare = freqs[freqs < min_freq].index.tolist()
            df_clean[column] = df_clean[column].replace({r: replace_with for r in rare})
            stats["merged_categories"] = rare
            
    # ------------------ F. TRANSFORMATIONS ------------------
    elif operation == "transform_scale":
        columns = params.get("columns", [])
        scale_type = params.get("scale_type", "standard") # "standard", "minmax", "robust", "log1p"
        valid_cols = [c for c in columns if c in df_clean.columns and pd.api.types.is_numeric_dtype(df_clean[c])]
        
        if valid_cols:
            if scale_type == "standard":
                scaler = StandardScaler()
                df_clean[valid_cols] = scaler.fit_transform(df_clean[valid_cols])
            elif scale_type == "minmax":
                scaler = MinMaxScaler()
                df_clean[valid_cols] = scaler.fit_transform(df_clean[valid_cols])
            elif scale_type == "robust":
                scaler = RobustScaler()
                df_clean[valid_cols] = scaler.fit_transform(df_clean[valid_cols])
            elif scale_type == "log1p":
                for c in valid_cols:
                    # Shift if negative
                    min_val = df_clean[c].min()
                    shift = abs(min_val) + 1e-5 if min_val < 0 else 0
                    df_clean[c] = np.log1p(df_clean[c] + shift)
                    
    stats["new_shape"] = list(df_clean.shape)
    return df_clean, stats

def preview_clean_operation(dataset_id: str, operation: str, params: Dict[str, Any]) -> Dict[str, Any]:
    """Generates before vs after comparison without saving to disk."""
    df, meta = get_dataset_df(dataset_id)
    df_clean, stats = execute_cleaning_logic(df, operation, params)
    
    # Sample up to 10 rows for before & after preview
    sample_cols = params.get("columns", list(df.columns[:8]))
    if isinstance(sample_cols, str):
        sample_cols = [sample_cols]
    valid_preview_cols = [c for c in sample_cols if c in df.columns and c in df_clean.columns]
    if not valid_preview_cols:
        valid_preview_cols = list(df_clean.columns[:8])
        
    before_rows = df[valid_preview_cols].head(8).replace({np.nan: None}).to_dict(orient="records")
    after_rows = df_clean[valid_preview_cols].head(8).replace({np.nan: None}).to_dict(orient="records")
    
    return {
        "stats": stats,
        "preview_columns": valid_preview_cols,
        "before_sample": before_rows,
        "after_sample": after_rows,
        "rows_diff": len(df_clean) - len(df),
        "columns_diff": len(df_clean.columns) - len(df.columns)
    }

def apply_clean_operation(dataset_id: str, operation: str, params: Dict[str, Any], summary: str) -> Dict[str, Any]:
    """Applies transformation and creates a new immutable version in database."""
    df, meta = get_dataset_df(dataset_id)
    df_clean, stats = execute_cleaning_logic(df, operation, params)
    
    new_version_number = meta["version_number"] + 1
    new_version_id, file_path = save_dataframe_version(
        dataset_id=dataset_id,
        version_number=new_version_number,
        df=df_clean,
        transformation_summary=summary or f"Applied {operation}",
        operation_details=stats
    )
    
    # Record in cleaning_history table
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
    INSERT INTO cleaning_history (id, dataset_id, version_id, operation_type, parameters, summary, created_at)
    VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        f"clean_{uuid.uuid4().hex[:10]}",
        dataset_id,
        new_version_id,
        operation,
        json.dumps(params),
        summary,
        datetime.utcnow().isoformat()
    ))
    conn.commit()
    conn.close()
    
    return {
        "dataset_id": dataset_id,
        "new_version_id": new_version_id,
        "new_version_number": new_version_number,
        "transformation_summary": summary,
        "stats": stats,
        "total_rows": len(df_clean),
        "total_columns": len(df_clean.columns)
    }

def get_cleaning_history(dataset_id: str) -> List[Dict[str, Any]]:
    """Retrieve full audit log of cleaning transformations."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM cleaning_history WHERE dataset_id = ? ORDER BY created_at ASC", (dataset_id,))
    rows = cursor.fetchall()
    conn.close()
    return [
        {
            "id": r["id"],
            "version_id": r["version_id"],
            "operation_type": r["operation_type"],
            "parameters": json.loads(r["parameters"]) if r["parameters"] else {},
            "summary": r["summary"],
            "created_at": r["created_at"]
        }
        for r in rows
    ]
