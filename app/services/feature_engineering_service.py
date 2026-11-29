from typing import Dict, Any, List, Optional, Tuple
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, OneHotEncoder, OrdinalEncoder, PolynomialFeatures
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif, f_regression, mutual_info_classif, mutual_info_regression, RFE
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

def apply_feature_transformation(
    df: pd.DataFrame,
    transformation_type: str,
    columns: List[str],
    parameters: Optional[Dict[str, Any]] = None
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Applies reproducible feature engineering transformations and returns new dataframe + metadata."""
    params = parameters or {}
    df_out = df.copy()
    valid_cols = [c for c in columns if c in df_out.columns]
    meta: Dict[str, Any] = {"transformation": transformation_type, "columns_targeted": valid_cols}
    
    # 1. Scaling
    if transformation_type == "standard_scaler":
        num_cols = [c for c in valid_cols if pd.api.types.is_numeric_dtype(df_out[c])]
        if num_cols:
            scaler = StandardScaler()
            df_out[num_cols] = scaler.fit_transform(df_out[num_cols])
            meta["scaled_columns"] = num_cols
            
    elif transformation_type == "minmax_scaler":
        num_cols = [c for c in valid_cols if pd.api.types.is_numeric_dtype(df_out[c])]
        if num_cols:
            scaler = MinMaxScaler()
            df_out[num_cols] = scaler.fit_transform(df_out[num_cols])
            meta["scaled_columns"] = num_cols
            
    elif transformation_type == "robust_scaler":
        num_cols = [c for c in valid_cols if pd.api.types.is_numeric_dtype(df_out[c])]
        if num_cols:
            scaler = RobustScaler()
            df_out[num_cols] = scaler.fit_transform(df_out[num_cols])
            meta["scaled_columns"] = num_cols
            
    elif transformation_type == "log_transform":
        num_cols = [c for c in valid_cols if pd.api.types.is_numeric_dtype(df_out[c])]
        new_cols = []
        for c in num_cols:
            new_name = f"{c}_log"
            min_val = df_out[c].min()
            shift = abs(min_val) + 1e-5 if min_val < 0 else 0
            df_out[new_name] = np.log1p(df_out[c] + shift)
            new_cols.append(new_name)
        meta["created_features"] = new_cols
        
    elif transformation_type == "binning":
        num_cols = [c for c in valid_cols if pd.api.types.is_numeric_dtype(df_out[c])]
        n_bins = int(params.get("n_bins", 5))
        strategy = params.get("strategy", "uniform") # "uniform" or "quantile"
        new_cols = []
        for c in num_cols:
            new_name = f"{c}_binned_{n_bins}"
            if strategy == "quantile":
                df_out[new_name] = pd.qcut(df_out[c], q=n_bins, labels=False, duplicates='drop').astype(str)
            else:
                df_out[new_name] = pd.cut(df_out[c], bins=n_bins, labels=False).astype(str)
            new_cols.append(new_name)
        meta["created_features"] = new_cols
        
    elif transformation_type == "polynomial":
        num_cols = [c for c in valid_cols if pd.api.types.is_numeric_dtype(df_out[c])][:5] # limit to 5 cols to avoid combinatorial explosion
        degree = int(params.get("degree", 2))
        poly = PolynomialFeatures(degree=degree, include_bias=False)
        poly_data = poly.fit_transform(df_out[num_cols].fillna(df_out[num_cols].median()))
        feat_names = [f"poly_{name.replace(' ', '_')}" for name in poly.get_feature_names_out(num_cols)]
        poly_df = pd.DataFrame(poly_data, columns=feat_names, index=df_out.index)
        for col in feat_names:
            if col not in df_out.columns:
                df_out[col] = poly_df[col]
        meta["created_features"] = feat_names
        
    # 2. Categorical Encodings
    elif transformation_type == "one_hot_encoding":
        drop_first = params.get("drop_first", True)
        cat_cols = [c for c in valid_cols if not pd.api.types.is_numeric_dtype(df_out[c]) or df_out[c].nunique() < 10]
        before_cols = set(df_out.columns)
        df_out = pd.get_dummies(df_out, columns=cat_cols, drop_first=drop_first, dtype=int)
        new_cols = list(set(df_out.columns) - before_cols)
        meta["encoded_columns"] = cat_cols
        meta["created_features"] = new_cols
        
    elif transformation_type == "ordinal_encoding":
        cat_cols = [c for c in valid_cols if not pd.api.types.is_numeric_dtype(df_out[c])]
        for c in cat_cols:
            df_out[f"{c}_encoded"] = df_out[c].astype('category').cat.codes
        meta["encoded_columns"] = cat_cols
        
    elif transformation_type == "frequency_encoding":
        for c in valid_cols:
            freq = df_out[c].value_counts(normalize=True).to_dict()
            df_out[f"{c}_freq"] = df_out[c].map(freq)
        meta["encoded_columns"] = valid_cols
        
    # 3. Date Feature Extraction
    elif transformation_type == "extract_date_parts":
        for c in valid_cols:
            dt = pd.to_datetime(df_out[c], errors='coerce')
            df_out[f"{c}_year"] = dt.dt.year
            df_out[f"{c}_month"] = dt.dt.month
            df_out[f"{c}_day"] = dt.dt.day
            df_out[f"{c}_dayofweek"] = dt.dt.dayofweek
            df_out[f"{c}_quarter"] = dt.dt.quarter
            meta["created_features"] = [f"{c}_year", f"{c}_month", f"{c}_day", f"{c}_dayofweek", f"{c}_quarter"]
            
    meta["final_shape"] = list(df_out.shape)
    return df_out, meta

def run_feature_selection(
    df: pd.DataFrame,
    target_column: str,
    method: str = "kbest", # "kbest", "mutual_info", "variance", "correlation"
    k: int = 8,
    task_type: str = "classification"
) -> Dict[str, Any]:
    """Runs scientific feature ranking and selection."""
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found")
        
    clean_df = df.dropna()
    y = clean_df[target_column]
    X = clean_df.drop(columns=[target_column])
    
    # Select only numeric features for calculation
    X_num = X.select_dtypes(include=[np.number])
    if X_num.empty or len(X_num.columns) < 2:
        return {"error": "Need at least 2 numerical features for feature selection"}
        
    feature_names = list(X_num.columns)
    scores = []
    
    if method == "variance":
        selector = VarianceThreshold(threshold=0.01)
        selector.fit(X_num)
        variances = X_num.var()
        for idx, col in enumerate(feature_names):
            scores.append({
                "feature": col,
                "score": round(float(variances[col]), 4),
                "selected": bool(selector.get_support()[idx])
            })
            
    elif method == "correlation":
        corrs = X_num.apply(lambda col: abs(stats.pearsonr(col, pd.to_numeric(y, errors='coerce').fillna(0))[0]) if pd.api.types.is_numeric_dtype(y) else 0)
        sorted_feats = corrs.sort_values(ascending=False)
        for idx, (col, score) in enumerate(sorted_feats.items()):
            scores.append({
                "feature": col,
                "score": round(float(score) if not np.isnan(score) else 0.0, 4),
                "selected": idx < k
            })
            
    elif method == "mutual_info":
        if task_type == "classification":
            mi = mutual_info_classif(X_num, y, random_state=42)
        else:
            mi = mutual_info_regression(X_num, y, random_state=42)
        indices = np.argsort(mi)[::-1]
        for rank, idx in enumerate(indices):
            scores.append({
                "feature": feature_names[idx],
                "score": round(float(mi[idx]), 4),
                "selected": rank < k
            })
            
    else: # kbest
        score_func = f_classif if task_type == "classification" else f_regression
        selector = SelectKBest(score_func=score_func, k=min(k, len(feature_names)))
        selector.fit(X_num, y)
        raw_scores = selector.scores_
        for idx, col in enumerate(feature_names):
            sc = raw_scores[idx]
            scores.append({
                "feature": col,
                "score": round(float(sc) if not np.isnan(sc) else 0.0, 4),
                "p_value": round(float(selector.pvalues_[idx]), 5) if selector.pvalues_ is not None else None,
                "selected": bool(selector.get_support()[idx])
            })
        scores.sort(key=lambda x: x["score"], reverse=True)
        
    return {
        "method": method,
        "task_type": task_type,
        "target_column": target_column,
        "k": k,
        "rankings": scores,
        "recommended_features": [s["feature"] for s in scores if s["selected"]]
    }
