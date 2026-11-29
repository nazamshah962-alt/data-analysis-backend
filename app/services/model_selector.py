from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np

def inspect_target_and_recommend(df: pd.DataFrame, target_column: str) -> Dict[str, Any]:
    """Inspects dataset target column, checks readiness, and recommends suitable ML algorithms."""
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' does not exist in dataset")
        
    series = df[target_column]
    n_unique = series.nunique(dropna=True)
    is_numeric = pd.api.types.is_numeric_dtype(series)
    
    # Task detection: if string or boolean or integer with <= 12 unique values -> Classification
    if not is_numeric or series.dtype == bool or (pd.api.types.is_integer_dtype(series) and n_unique <= 12):
        task_type = "classification"
    else:
        task_type = "regression"
        
    # Dataset readiness checks
    readiness_issues = []
    
    # 1. Target missingness
    target_missing = int(series.isna().sum())
    if target_missing > 0:
        readiness_issues.append({
            "severity": "high",
            "type": "target_missing_values",
            "message": f"Target column '{target_column}' contains {target_missing} missing values. Rows with missing target will be dropped prior to training."
        })
        
    # 2. Class imbalance (for classification)
    class_distribution = {}
    if task_type == "classification":
        val_counts = series.value_counts(dropna=True)
        class_distribution = {str(k): int(v) for k, v in val_counts.items()}
        if len(val_counts) >= 2:
            imbalance_ratio = val_counts.iloc[0] / max(val_counts.iloc[-1], 1)
            if imbalance_ratio > 4.0:
                readiness_issues.append({
                    "severity": "medium",
                    "type": "class_imbalance",
                    "message": f"Class imbalance detected (ratio {imbalance_ratio:.1f}:1). Stratified train/test splitting and F1/PR-AUC evaluation recommended."
                })
                
    # 3. Possible leakage columns (ID columns, etc.)
    leakage_candidates = []
    for c in df.columns:
        if c != target_column:
            c_lower = c.lower()
            if any(term in c_lower for term in ["id", "uuid", "index", "key", "number"]) and df[c].nunique() > len(df) * 0.7:
                leakage_candidates.append(c)
                
    if leakage_candidates:
        readiness_issues.append({
            "severity": "medium",
            "type": "potential_data_leakage",
            "message": f"Features like {', '.join(leakage_candidates)} resemble unique identifiers and should be excluded to prevent overfitting."
        })
        
    # 4. Feature recommendations
    feature_candidates = [c for c in df.columns if c != target_column and c not in leakage_candidates]
    
    # 5. Algorithm Recommendations
    if task_type == "classification":
        algorithms = [
            {
                "id": "random_forest",
                "name": "Random Forest Classifier",
                "category": "Ensemble",
                "suitability": "Highly Recommended",
                "pros": "Handles non-linear relationships, robust to outliers and collinearity, gives feature importance.",
                "cons": "Can be computationally intensive with large ensembles.",
                "complexity": "Medium"
            },
            {
                "id": "gradient_boosting",
                "name": "Gradient Boosting (GBM)",
                "category": "Ensemble",
                "suitability": "Highly Recommended",
                "pros": "High predictive accuracy, sequentially optimizes residual errors.",
                "cons": "Prone to overfitting if hyperparameters are not tuned carefully.",
                "complexity": "High"
            },
            {
                "id": "hist_gradient_boosting",
                "name": "Histogram Gradient Boosting",
                "category": "Ensemble",
                "suitability": "Recommended for Speed",
                "pros": "Extremely fast bin-based boosting inspired by LightGBM, handles missing values natively.",
                "cons": "Slightly less interpretable than single trees.",
                "complexity": "Medium"
            },
            {
                "id": "logistic_regression",
                "name": "Logistic Regression",
                "category": "Linear Model",
                "suitability": "Baseline Benchmark",
                "pros": "Highly interpretable, fast training, outputs calibrated probabilities.",
                "cons": "Assumes linear decision boundary in log-odds space.",
                "complexity": "Low"
            },
            {
                "id": "decision_tree",
                "name": "Decision Tree",
                "category": "Tree",
                "suitability": "Interpretable",
                "pros": "White-box model, easily visualized rules, handles mixed types.",
                "cons": "High variance, susceptible to overfitting without pruning.",
                "complexity": "Low"
            },
            {
                "id": "svm",
                "name": "Support Vector Machine (SVC)",
                "category": "Kernel Method",
                "suitability": "Effective for Complex Boundaries",
                "pros": "Effective in high dimensional spaces, robust to margin violations.",
                "cons": "Requires feature scaling, slower training on larger datasets.",
                "complexity": "High"
            },
            {
                "id": "knn",
                "name": "K-Nearest Neighbors (KNN)",
                "category": "Instance-based",
                "suitability": "Good for Local Clusters",
                "pros": "Non-parametric, simple to understand.",
                "cons": "Computationally heavy during inference, sensitive to feature scale.",
                "complexity": "Medium"
            },
            {
                "id": "naive_bayes",
                "name": "Gaussian Naive Bayes",
                "category": "Probabilistic",
                "suitability": "Fast Probabilistic Baseline",
                "pros": "Very fast, small parameter space.",
                "cons": "Strong assumption of conditional feature independence.",
                "complexity": "Low"
            }
        ]
    else: # Regression
        algorithms = [
            {
                "id": "random_forest_regressor",
                "name": "Random Forest Regressor",
                "category": "Ensemble",
                "suitability": "Highly Recommended",
                "pros": "Captures non-linear dependencies without scaling, robust against outliers.",
                "cons": "Cannot extrapolate outside the training target range.",
                "complexity": "Medium"
            },
            {
                "id": "gradient_boosting_regressor",
                "name": "Gradient Boosting Regressor",
                "category": "Ensemble",
                "suitability": "Highly Recommended",
                "pros": "State-of-the-art tabular accuracy, optimizes differentiable loss functions.",
                "cons": "Requires careful tuning of learning rate and tree depth.",
                "complexity": "High"
            },
            {
                "id": "ridge_regression",
                "name": "Ridge Regression (L2)",
                "category": "Regularized Linear",
                "suitability": "Robust Linear Baseline",
                "pros": "Addresses multicollinearity, provides stable coefficients.",
                "cons": "Assumes linear relationships.",
                "complexity": "Low"
            },
            {
                "id": "lasso_regression",
                "name": "Lasso Regression (L1)",
                "category": "Regularized Linear",
                "suitability": "Feature Sparsity",
                "pros": "Performs automatic feature selection by zeroing non-informative coefficients.",
                "cons": "Arbitrarily picks one variable among highly correlated pairs.",
                "complexity": "Low"
            },
            {
                "id": "linear_regression",
                "name": "Ordinary Least Squares (OLS)",
                "category": "Linear Model",
                "suitability": "Classical Benchmark",
                "pros": "Clear statistical interpretation, closed-form solution.",
                "cons": "Sensitive to outliers and multicollinearity.",
                "complexity": "Low"
            },
            {
                "id": "decision_tree_regressor",
                "name": "Decision Tree Regressor",
                "category": "Tree",
                "suitability": "Interpretable Non-linear",
                "pros": "Captures non-linearities, easy to interpret.",
                "cons": "Piecewise constant predictions, prone to overfitting.",
                "complexity": "Low"
            },
            {
                "id": "knn_regressor",
                "name": "K-Nearest Neighbors Regressor",
                "category": "Instance-based",
                "suitability": "Smooth Local Fitting",
                "pros": "Captures complex local topologies.",
                "cons": "Memory intensive, affected by curse of dimensionality.",
                "complexity": "Medium"
            }
        ]
        
    return {
        "target_column": target_column,
        "suggested_task": task_type,
        "target_unique_count": n_unique,
        "class_distribution": class_distribution,
        "readiness_status": "Ready" if len(readiness_issues) == 0 else "Review Recommended",
        "readiness_issues": readiness_issues,
        "suggested_features": feature_candidates,
        "suggested_exclusions": leakage_candidates,
        "recommended_algorithms": algorithms
    }
