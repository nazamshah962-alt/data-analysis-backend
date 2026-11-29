import os
import uuid
import json
import time
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# Classification Algorithms
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

# Regression Algorithms
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor

from app.config import settings
from app.database import get_connection
from app.services.data_loader import get_dataset_df
from app.services.model_evaluator import evaluate_classification_model, evaluate_regression_model

def get_algorithm_instance(algorithm_id: str, custom_params: Optional[Dict[str, Any]] = None):
    """Instantiates algorithm with default or custom parameters."""
    p = custom_params or {}
    
    # Classification
    if algorithm_id == "random_forest":
        return RandomForestClassifier(
            n_estimators=int(p.get("n_estimators", 100)),
            max_depth=int(p.get("max_depth", 10)) if p.get("max_depth") else None,
            random_state=42
        )
    elif algorithm_id == "gradient_boosting":
        return GradientBoostingClassifier(
            n_estimators=int(p.get("n_estimators", 100)),
            learning_rate=float(p.get("learning_rate", 0.1)),
            random_state=42
        )
    elif algorithm_id == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(random_state=42)
    elif algorithm_id == "extra_trees":
        return ExtraTreesClassifier(n_estimators=int(p.get("n_estimators", 100)), random_state=42)
    elif algorithm_id == "logistic_regression":
        return LogisticRegression(C=float(p.get("C", 1.0)), max_iter=1000, random_state=42)
    elif algorithm_id == "decision_tree":
        return DecisionTreeClassifier(max_depth=int(p.get("max_depth", 5)), random_state=42)
    elif algorithm_id == "svm":
        return SVC(C=float(p.get("C", 1.0)), probability=True, random_state=42)
    elif algorithm_id == "knn":
        return KNeighborsClassifier(n_neighbors=int(p.get("n_neighbors", 5)))
    elif algorithm_id == "naive_bayes":
        return GaussianNB()
        
    # Regression
    elif algorithm_id == "random_forest_regressor":
        return RandomForestRegressor(
            n_estimators=int(p.get("n_estimators", 100)),
            max_depth=int(p.get("max_depth", 10)) if p.get("max_depth") else None,
            random_state=42
        )
    elif algorithm_id == "gradient_boosting_regressor":
        return GradientBoostingRegressor(
            n_estimators=int(p.get("n_estimators", 100)),
            learning_rate=float(p.get("learning_rate", 0.1)),
            random_state=42
        )
    elif algorithm_id == "hist_gradient_boosting_regressor":
        return HistGradientBoostingRegressor(random_state=42)
    elif algorithm_id == "linear_regression":
        return LinearRegression()
    elif algorithm_id == "ridge_regression":
        return Ridge(alpha=float(p.get("alpha", 1.0)))
    elif algorithm_id == "lasso_regression":
        return Lasso(alpha=float(p.get("alpha", 0.1)))
    elif algorithm_id == "elastic_net":
        return ElasticNet(alpha=float(p.get("alpha", 0.1)), l1_ratio=float(p.get("l1_ratio", 0.5)))
    elif algorithm_id == "decision_tree_regressor":
        return DecisionTreeRegressor(max_depth=int(p.get("max_depth", 5)), random_state=42)
    elif algorithm_id == "knn_regressor":
        return KNeighborsRegressor(n_neighbors=int(p.get("n_neighbors", 5)))
    elif algorithm_id == "svr":
        return SVR(C=float(p.get("C", 1.0)))
    else:
        raise ValueError(f"Unsupported algorithm: {algorithm_id}")

def get_tuning_grid(algorithm_id: str) -> Dict[str, List[Any]]:
    """Returns focused parameter search grid for hyperparameter tuning."""
    if algorithm_id in ("random_forest", "random_forest_regressor"):
        return {
            "estimator__n_estimators": [50, 100, 150],
            "estimator__max_depth": [5, 10, None]
        }
    elif algorithm_id in ("gradient_boosting", "gradient_boosting_regressor"):
        return {
            "estimator__n_estimators": [50, 100],
            "estimator__learning_rate": [0.05, 0.1, 0.2]
        }
    elif algorithm_id == "logistic_regression":
        return {"estimator__C": [0.1, 1.0, 10.0]}
    elif algorithm_id in ("ridge_regression", "lasso_regression"):
        return {"estimator__alpha": [0.01, 0.1, 1.0, 10.0]}
    elif algorithm_id in ("knn", "knn_regressor"):
        return {"estimator__n_neighbors": [3, 5, 7, 9]}
    return {}

def train_and_evaluate_model(
    dataset_id: str,
    target_column: str,
    features: List[str],
    task_type: str,
    algorithm: str,
    parameters: Optional[Dict[str, Any]] = None,
    test_size: float = 0.2,
    random_state: int = 42,
    cv_folds: int = 5,
    tune_hyperparameters: bool = False
) -> Dict[str, Any]:
    """Trains model without data leakage using Scikit-Learn Pipelines and evaluates on held-out test data."""
    start_time = time.time()
    
    df, meta = get_dataset_df(dataset_id)
    
    # Drop rows missing the target variable
    clean_df = df.dropna(subset=[target_column]).copy()
    valid_features = [f for f in features if f in clean_df.columns and f != target_column]
    
    if len(valid_features) == 0:
        raise ValueError("At least one valid predictive feature must be provided")
        
    X = clean_df[valid_features]
    y = clean_df[target_column]
    
    # Identify numeric vs categorical features for leak-free pipeline preprocessing
    num_cols = [c for c in valid_features if pd.api.types.is_numeric_dtype(X[c])]
    cat_cols = [c for c in valid_features if c not in num_cols]
    
    transformers = []
    if num_cols:
        num_pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        transformers.append(('num', num_pipeline, num_cols))
        
    if cat_cols:
        cat_pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])
        transformers.append(('cat', cat_pipeline, cat_cols))
        
    preprocessor = ColumnTransformer(transformers=transformers)
    
    # Train / Test Split
    stratify = y if task_type == "classification" and y.nunique() <= 10 and min(y.value_counts()) >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )
    
    # Base model
    base_estimator = get_algorithm_instance(algorithm, parameters)
    full_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('estimator', base_estimator)
    ])
    
    # Hyperparameter Tuning
    best_params = {}
    if tune_hyperparameters:
        grid = get_tuning_grid(algorithm)
        if grid:
            scoring = 'f1_weighted' if task_type == 'classification' else 'r2'
            search = GridSearchCV(full_pipeline, grid, cv=3, scoring=scoring, n_jobs=-1)
            search.fit(X_train, y_train)
            full_pipeline = search.best_estimator_
            best_params = {k.replace("estimator__", ""): v for k, v in search.best_params_.items()}
        else:
            full_pipeline.fit(X_train, y_train)
    else:
        full_pipeline.fit(X_train, y_train)
        
    # Cross-validation scores on training set only (preventing test set leakage)
    cv_metric = 'f1_weighted' if task_type == 'classification' else 'r2'
    cv_scores = cross_val_score(full_pipeline, X_train, y_train, cv=min(cv_folds, len(X_train)), scoring=cv_metric)
    
    # Predictions
    y_pred_train = full_pipeline.predict(X_train)
    y_pred_test = full_pipeline.predict(X_test)
    
    # Feature Importances (if supported)
    feature_importances = []
    fitted_estimator = full_pipeline.named_steps['estimator']
    if hasattr(fitted_estimator, 'feature_importances_'):
        try:
            # Extract transformed feature names
            feat_names = []
            if num_cols:
                feat_names.extend(num_cols)
            if cat_cols:
                onehot = full_pipeline.named_steps['preprocessor'].named_transformers_['cat'].named_steps['onehot']
                feat_names.extend(list(onehot.get_feature_names_out(cat_cols)))
                
            imps = fitted_estimator.feature_importances_
            if len(imps) == len(feat_names):
                pairs = sorted(zip(feat_names, imps), key=lambda x: x[1], reverse=True)
                feature_importances = [{"feature": f, "importance": round(float(imp), 4)} for f, imp in pairs[:15]]
        except Exception:
            pass
            
    training_time_sec = round(time.time() - start_time, 2)
    
    # Detailed Evaluation
    if task_type == "classification":
        y_proba_test = None
        if hasattr(full_pipeline, "predict_proba"):
            try:
                y_proba_test = full_pipeline.predict_proba(X_test)
            except Exception:
                pass
        eval_results = evaluate_classification_model(
            y_true_train=y_train.values,
            y_pred_train=y_pred_train,
            y_true_test=y_test.values,
            y_pred_test=y_pred_test,
            y_proba_test=y_proba_test,
            classes=fitted_estimator.classes_ if hasattr(fitted_estimator, "classes_") else None,
            cv_scores=list(cv_scores)
        )
    else:
        eval_results = evaluate_regression_model(
            y_true_train=y_train.values,
            y_pred_train=y_pred_train,
            y_true_test=y_test.values,
            y_pred_test=y_pred_test,
            n_features=len(valid_features),
            cv_scores=list(cv_scores)
        )
        
    eval_results["training_time_seconds"] = training_time_sec
    eval_results["feature_importances"] = feature_importances
    eval_results["best_params"] = best_params
    
    # Save Model Artifact
    experiment_id = f"exp_{uuid.uuid4().hex[:10]}"
    model_artifact_path = settings.STORAGE_PATH / "models" / f"{experiment_id}.joblib"
    joblib.dump(full_pipeline, model_artifact_path)
    
    # Store in SQLite ml_experiments table
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
    INSERT INTO ml_experiments (
        id, dataset_id, version_id, target_column, task_type, algorithm, parameters,
        features_used, metrics, train_test_split, model_artifact_path, overfitting_analysis,
        ai_interpretation, created_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        experiment_id,
        dataset_id,
        meta["current_version_id"],
        target_column,
        task_type,
        algorithm,
        json.dumps(best_params or parameters or {}),
        json.dumps(valid_features),
        json.dumps(eval_results["metrics"]),
        json.dumps({"test_size": test_size, "train_rows": len(X_train), "test_rows": len(X_test)}),
        str(model_artifact_path),
        json.dumps(eval_results["overfitting_analysis"]),
        "",
        datetime.utcnow().isoformat()
    ))
    conn.commit()
    conn.close()
    
    eval_results["experiment_id"] = experiment_id
    eval_results["algorithm"] = algorithm
    eval_results["target_column"] = target_column
    eval_results["features_count"] = len(valid_features)
    eval_results["dataset_id"] = dataset_id
    
    return eval_results

def list_ml_experiments(dataset_id: str) -> List[Dict[str, Any]]:
    """Lists all ML experiments conducted for a dataset."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM ml_experiments WHERE dataset_id = ? ORDER BY created_at DESC", (dataset_id,))
    rows = cursor.fetchall()
    conn.close()
    return [
        {
            "id": r["id"],
            "dataset_id": r["dataset_id"],
            "target_column": r["target_column"],
            "task_type": r["task_type"],
            "algorithm": r["algorithm"],
            "parameters": json.loads(r["parameters"]) if r["parameters"] else {},
            "features_used": json.loads(r["features_used"]) if r["features_used"] else [],
            "metrics": json.loads(r["metrics"]) if r["metrics"] else {},
            "train_test_split": json.loads(r["train_test_split"]) if r["train_test_split"] else {},
            "overfitting_analysis": json.loads(r["overfitting_analysis"]) if r["overfitting_analysis"] else {},
            "created_at": r["created_at"]
        }
        for r in rows
    ]
