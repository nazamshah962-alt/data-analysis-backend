from typing import Dict, Any, List
import pandas as pd
import numpy as np

def compute_data_quality(df: pd.DataFrame) -> Dict[str, Any]:
    total_rows = len(df)
    total_cols = len(df.columns)
    total_cells = total_rows * total_cols
    
    # 1. Missing values
    col_missing = df.isna().sum().to_dict()
    total_missing_cells = int(df.isna().sum().sum())
    missing_pct = round((total_missing_cells / max(total_cells, 1)) * 100, 2)
    
    missing_by_col = [
        {
            "column": str(col),
            "missing_count": int(count),
            "missing_percentage": round((count / max(total_rows, 1)) * 100, 2)
        }
        for col, count in col_missing.items() if count > 0
    ]
    missing_by_col.sort(key=lambda x: x["missing_count"], reverse=True)
    
    # 2. Duplicate rows
    duplicate_rows_count = int(df.duplicated().sum())
    duplicate_rows_pct = round((duplicate_rows_count / max(total_rows, 1)) * 100, 2)
    
    # 3. Duplicate column names
    col_names = [str(c) for c in df.columns]
    dup_cols = [c for c in set(col_names) if col_names.count(c) > 1]
    
    # 4. Constant / Zero-variance columns
    constant_cols = [str(c) for c in df.columns if df[c].nunique(dropna=False) <= 1]
    
    # 5. High cardinality categorical columns (potential identifier or high-entropy text)
    high_cardinality_cols = []
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            unique_cnt = df[c].nunique()
            if unique_cnt > 50 and (unique_cnt / max(total_rows, 1)) > 0.4:
                high_cardinality_cols.append({
                    "column": str(c),
                    "unique_count": unique_cnt,
                    "ratio": round(unique_cnt / max(total_rows, 1), 3)
                })
                
    # 6. Infinite & Extreme values in numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    inf_count = 0
    outlier_summary = []
    
    for c in numeric_cols:
        series = df[c].dropna()
        if len(series) == 0:
            continue
            
        infs = int(np.isinf(series).sum())
        inf_count += infs
        
        # IQR outliers
        q25 = series.quantile(0.25)
        q75 = series.quantile(0.75)
        iqr = q75 - q25
        if iqr > 0:
            lower_bound = q25 - 1.5 * iqr
            upper_bound = q75 + 1.5 * iqr
            outlier_cnt = int(((series < lower_bound) | (series > upper_bound)).sum())
            if outlier_cnt > 0:
                outlier_summary.append({
                    "column": str(c),
                    "outlier_count": outlier_cnt,
                    "outlier_percentage": round((outlier_cnt / max(len(series), 1)) * 100, 2),
                    "lower_bound": round(float(lower_bound), 3),
                    "upper_bound": round(float(upper_bound), 3)
                })
                
    # 7. Transparent Data Quality Score (0 to 100)
    score = 100.0
    deductions = []
    
    # Missing cells deduction (up to 35 points)
    if missing_pct > 0:
        missing_penalty = min(round(missing_pct * 1.5, 1), 35.0)
        score -= missing_penalty
        deductions.append(f"-{missing_penalty} pts: {missing_pct}% missing values across dataset")
        
    # Duplicate rows deduction (up to 15 points)
    if duplicate_rows_pct > 0:
        dup_penalty = min(round(duplicate_rows_pct * 2.0, 1), 15.0)
        score -= dup_penalty
        deductions.append(f"-{dup_penalty} pts: {duplicate_rows_pct}% exact duplicate rows")
        
    # Constant columns deduction
    if constant_cols:
        const_penalty = min(len(constant_cols) * 8.0, 20.0)
        score -= const_penalty
        deductions.append(f"-{const_penalty} pts: {len(constant_cols)} constant column(s) carrying zero variance")
        
    # Infinite values deduction
    if inf_count > 0:
        score -= 10.0
        deductions.append(f"-10 pts: Found {inf_count} infinite values (inf/-inf)")
        
    # Extreme outlier penalty
    if outlier_summary:
        avg_outlier_pct = np.mean([x["outlier_percentage"] for x in outlier_summary])
        outlier_penalty = min(round(avg_outlier_pct * 0.5, 1), 12.0)
        score -= outlier_penalty
        deductions.append(f"-{outlier_penalty} pts: Outliers present in {len(outlier_summary)} numerical columns")
        
    final_score = max(0, min(100, round(score)))
    
    # Grade & status
    if final_score >= 85:
        grade = "Excellent"
        color = "emerald"
    elif final_score >= 70:
        grade = "Good"
        color = "blue"
    elif final_score >= 50:
        grade = "Fair"
        color = "amber"
    else:
        grade = "Needs Attention"
        color = "rose"
        
    # Recommended Action Items
    actions = []
    if missing_by_col:
        actions.append({
            "issue": f"{len(missing_by_col)} columns have missing values",
            "action": "Use Data Cleaning Studio to impute (mean/median/KNN) or drop rows/columns",
            "priority": "High" if missing_pct > 5 else "Medium"
        })
    if duplicate_rows_count > 0:
        actions.append({
            "issue": f"{duplicate_rows_count} duplicate rows detected ({duplicate_rows_pct}%)",
            "action": "Remove duplicate rows to prevent training bias and inflated sample sizes",
            "priority": "High"
        })
    if constant_cols:
        actions.append({
            "issue": f"Columns {', '.join(constant_cols)} have no variance",
            "action": "Drop constant columns as they provide zero statistical information",
            "priority": "Medium"
        })
    if outlier_summary:
        actions.append({
            "issue": f"Potential outliers detected in {len(outlier_summary)} numerical features",
            "action": "Review outlier distribution in Cleaning Studio: apply IQR capping or Winsorization",
            "priority": "Low"
        })
        
    return {
        "quality_score": final_score,
        "grade": grade,
        "color": color,
        "deductions": deductions,
        "metrics": {
            "total_rows": total_rows,
            "total_columns": total_cols,
            "total_cells": total_cells,
            "missing_cells": total_missing_cells,
            "missing_percentage": missing_pct,
            "duplicate_rows": duplicate_rows_count,
            "duplicate_percentage": duplicate_rows_pct,
            "constant_columns_count": len(constant_cols),
            "infinite_values_count": inf_count,
            "outlier_columns_count": len(outlier_summary)
        },
        "details": {
            "missing_by_column": missing_by_col,
            "duplicate_columns": dup_cols,
            "constant_columns": constant_cols,
            "high_cardinality_columns": high_cardinality_cols,
            "outlier_summary": outlier_summary
        },
        "recommended_actions": actions
    }
