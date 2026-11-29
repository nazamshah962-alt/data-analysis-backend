from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report, roc_curve, precision_recall_curve,
    mean_absolute_error, mean_squared_error, r2_score
)

def evaluate_classification_model(
    y_true_train: np.ndarray,
    y_pred_train: np.ndarray,
    y_true_test: np.ndarray,
    y_pred_test: np.ndarray,
    y_proba_test: Optional[np.ndarray] = None,
    classes: Optional[List[Any]] = None,
    cv_scores: Optional[List[float]] = None
) -> Dict[str, Any]:
    """Generates rigorous metrics, confusion matrices, ROC/PR curves, and overfitting diagnostics."""
    
    unique_classes = list(classes) if classes is not None else sorted(list(set(y_true_test)))
    class_labels = [str(c) for c in unique_classes]
    is_binary = len(unique_classes) == 2
    
    # Test Metrics
    acc_test = accuracy_score(y_true_test, y_pred_test)
    prec_test = precision_score(y_true_test, y_pred_test, average='weighted', zero_division=0)
    rec_test = recall_score(y_true_test, y_pred_test, average='weighted', zero_division=0)
    f1_test = f1_score(y_true_test, y_pred_test, average='weighted', zero_division=0)
    
    # Train Metrics (for overfitting check)
    acc_train = accuracy_score(y_true_train, y_pred_train)
    f1_train = f1_score(y_true_train, y_pred_train, average='weighted', zero_division=0)
    
    # ROC-AUC calculation
    roc_auc = None
    roc_curve_data = []
    pr_curve_data = []
    
    if y_proba_test is not None:
        try:
            if is_binary:
                # Use probabilities for positive class
                pos_idx = 1 if y_proba_test.shape[1] > 1 else 0
                pos_proba = y_proba_test[:, pos_idx]
                roc_auc = float(roc_auc_score(y_true_test, pos_proba))
                
                fpr, tpr, thresh = roc_curve(y_true_test, pos_proba, pos_label=unique_classes[1])
                # Downsample ROC curve points for clean UI rendering
                step = max(1, len(fpr) // 50)
                roc_curve_data = [{"fpr": round(float(f), 4), "tpr": round(float(t), 4)} for f, t in zip(fpr[::step], tpr[::step])]
                
                prec_pts, rec_pts, _ = precision_recall_curve(y_true_test, pos_proba, pos_label=unique_classes[1])
                step_pr = max(1, len(prec_pts) // 50)
                pr_curve_data = [{"recall": round(float(r), 4), "precision": round(float(p), 4)} for r, p in zip(rec_pts[::step_pr], prec_pts[::step_pr])]
            else:
                roc_auc = float(roc_auc_score(y_true_test, y_proba_test, multi_class='ovr', average='weighted'))
        except Exception:
            roc_auc = None
            
    # Confusion Matrix
    cm = confusion_matrix(y_true_test, y_pred_test, labels=unique_classes)
    cm_normalized = confusion_matrix(y_true_test, y_pred_test, labels=unique_classes, normalize='true')
    
    # Per-class classification report
    report_dict = classification_report(y_true_test, y_pred_test, labels=unique_classes, output_dict=True, zero_division=0)
    per_class_metrics = []
    for c in unique_classes:
        c_str = str(c)
        if c_str in report_dict:
            per_class_metrics.append({
                "class": c_str,
                "precision": round(float(report_dict[c_str]["precision"]), 4),
                "recall": round(float(report_dict[c_str]["recall"]), 4),
                "f1_score": round(float(report_dict[c_str]["f1-score"]), 4),
                "support": int(report_dict[c_str]["support"])
            })
            
    # Overfitting Diagnostic
    f1_gap = max(0.0, f1_train - f1_test)
    cv_mean = float(np.mean(cv_scores)) if cv_scores else None
    
    if f1_gap > 0.15:
        risk_level = "Severe Overfitting Risk"
        risk_color = "rose"
        risk_desc = f"Model performs {f1_gap*100:.1f}% higher on training set than test set. Regularization or simpler architecture advised."
    elif f1_gap > 0.08:
        risk_level = "Moderate Generalization Gap"
        risk_color = "amber"
        risk_desc = f"Noticeable divergence ({f1_gap*100:.1f}%) between train and test performance. Monitor with cross-validation."
    elif f1_test < 0.60:
        risk_level = "Potential Underfitting"
        risk_color = "amber"
        risk_desc = "Both train and test performance are modest. Consider richer features or higher model capacity."
    else:
        risk_level = "Well Generalized"
        risk_color = "emerald"
        risk_desc = f"Small generalization gap ({f1_gap*100:.1f}%). Model demonstrates solid out-of-sample stability."
        
    return {
        "task_type": "classification",
        "primary_metric": "f1_score",
        "metrics": {
            "accuracy": round(float(acc_test), 4),
            "precision": round(float(prec_test), 4),
            "recall": round(float(rec_test), 4),
            "f1_score": round(float(f1_test), 4),
            "roc_auc": round(float(roc_auc), 4) if roc_auc is not None else None,
            "train_accuracy": round(float(acc_train), 4),
            "train_f1": round(float(f1_train), 4),
            "cv_mean_score": round(cv_mean, 4) if cv_mean is not None else None,
            "cv_std_score": round(float(np.std(cv_scores)), 4) if cv_scores else None
        },
        "confusion_matrix": {
            "classes": class_labels,
            "matrix": cm.tolist(),
            "normalized": np.round(cm_normalized, 3).tolist()
        },
        "per_class_report": per_class_metrics,
        "roc_curve": roc_curve_data,
        "pr_curve": pr_curve_data,
        "overfitting_analysis": {
            "risk_level": risk_level,
            "risk_color": risk_color,
            "description": risk_desc,
            "train_score": round(float(f1_train), 4),
            "cv_score": round(cv_mean, 4) if cv_mean else None,
            "test_score": round(float(f1_test), 4),
            "generalization_gap": round(float(f1_gap), 4)
        }
    }

def evaluate_regression_model(
    y_true_train: np.ndarray,
    y_pred_train: np.ndarray,
    y_true_test: np.ndarray,
    y_pred_test: np.ndarray,
    n_features: int,
    cv_scores: Optional[List[float]] = None
) -> Dict[str, Any]:
    """Generates evaluation metrics, residual diagnostics, and actual vs predicted coordinates."""
    
    # Test Metrics
    mae_test = mean_absolute_error(y_true_test, y_pred_test)
    mse_test = mean_squared_error(y_true_test, y_pred_test)
    rmse_test = np.sqrt(mse_test)
    r2_test = r2_score(y_true_test, y_pred_test)
    
    # Adjusted R2
    n_test = len(y_true_test)
    adj_r2 = 1 - (1 - r2_test) * (n_test - 1) / max(n_test - n_features - 1, 1)
    
    # Safe MAPE (avoid division by 0)
    non_zero = y_true_test != 0
    mape = float(np.mean(np.abs((y_true_test[non_zero] - y_pred_test[non_zero]) / y_true_test[non_zero])) * 100) if np.any(non_zero) else None
    
    # Train Metrics (for overfitting check)
    r2_train = r2_score(y_true_train, y_pred_train)
    
    # Actual vs Predicted points (sampled up to 500 points for responsiveness)
    sample_indices = np.random.choice(len(y_true_test), size=min(400, len(y_true_test)), replace=False)
    actual_vs_pred = [
        {"actual": round(float(y_true_test[i]), 3), "predicted": round(float(y_pred_test[i]), 3)}
        for i in sample_indices
    ]
    
    # Residuals (y_true - y_pred)
    residuals = y_true_test - y_pred_test
    res_sample = [
        {"predicted": round(float(y_pred_test[i]), 3), "residual": round(float(residuals[i]), 3)}
        for i in sample_indices
    ]
    
    # Residuals histogram bins
    res_counts, res_edges = np.histogram(residuals, bins=15)
    res_dist = [
        {"bin": f"{res_edges[i]:.1f} to {res_edges[i+1]:.1f}", "count": int(res_counts[i])}
        for i in range(len(res_counts))
    ]
    
    # Overfitting Check
    r2_gap = max(0.0, r2_train - r2_test)
    cv_mean = float(np.mean(cv_scores)) if cv_scores else None
    
    if r2_gap > 0.20:
        risk_level = "Severe Overfitting Risk"
        risk_color = "rose"
        risk_desc = f"Train R² ({r2_train:.3f}) is substantially higher than Test R² ({r2_test:.3f}). Increase regularization or reduce feature complexity."
    elif r2_gap > 0.10:
        risk_level = "Moderate Generalization Gap"
        risk_color = "amber"
        risk_desc = f"Moderate performance gap (R² drop of {r2_gap:.3f}). Model may be slightly memorizing noise."
    elif r2_test < 0.30:
        risk_level = "Potential Underfitting"
        risk_color = "amber"
        risk_desc = "Low R² score across both splits. Non-linear relationships or additional predictive signals may be required."
    else:
        risk_level = "Well Generalized"
        risk_color = "emerald"
        risk_desc = f"Solid generalization stability (R² test: {r2_test:.3f}, train: {r2_train:.3f})."
        
    return {
        "task_type": "regression",
        "primary_metric": "r2",
        "metrics": {
            "r2": round(float(r2_test), 4),
            "adjusted_r2": round(float(adj_r2), 4),
            "mae": round(float(mae_test), 4),
            "mse": round(float(mse_test), 4),
            "rmse": round(float(rmse_test), 4),
            "mape": round(float(mape), 2) if mape is not None else None,
            "train_r2": round(float(r2_train), 4),
            "cv_mean_score": round(cv_mean, 4) if cv_mean is not None else None,
            "cv_std_score": round(float(np.std(cv_scores)), 4) if cv_scores else None
        },
        "actual_vs_predicted": actual_vs_pred,
        "residual_plot": res_sample,
        "residual_distribution": res_dist,
        "overfitting_analysis": {
            "risk_level": risk_level,
            "risk_color": risk_color,
            "description": risk_desc,
            "train_score": round(float(r2_train), 4),
            "cv_score": round(cv_mean, 4) if cv_mean else None,
            "test_score": round(float(r2_test), 4),
            "generalization_gap": round(float(r2_gap), 4)
        }
    }
