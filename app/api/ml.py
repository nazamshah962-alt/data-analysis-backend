from typing import List, Dict, Any, Optional
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.services.data_loader import get_dataset_df
from app.services.model_selector import inspect_target_and_recommend
from app.services.model_trainer import train_and_evaluate_model, list_ml_experiments
from app.services.gemini_service import interpret_model_experiment

router = APIRouter(prefix="", tags=["Machine Learning"])

class RecommendRequest(BaseModel):
    target_column: str

class TrainModelRequest(BaseModel):
    target_column: str
    features: List[str]
    task_type: str # "classification" or "regression"
    algorithm: str
    parameters: Optional[Dict[str, Any]] = None
    test_size: float = 0.2
    random_state: int = 42
    cv_folds: int = 5
    tune_hyperparameters: bool = False

class MultiTrainRequest(BaseModel):
    target_column: str
    features: List[str]
    task_type: str
    algorithms: List[str]
    test_size: float = 0.2
    random_state: int = 42

@router.post("/{dataset_id}/recommend")
def recommend_models(dataset_id: str, req: RecommendRequest):
    """Inspects target column, checks dataset readiness, and recommends suitable algorithms."""
    try:
        df, meta = get_dataset_df(dataset_id)
        result = inspect_target_and_recommend(df, req.target_column)
        return {"success": True, "recommendation": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/{dataset_id}/train")
async def train_single_model(dataset_id: str, req: TrainModelRequest):
    """Trains algorithm with leak-free pipeline, evaluates on test data, and records experiment."""
    try:
        result = train_and_evaluate_model(
            dataset_id=dataset_id,
            target_column=req.target_column,
            features=req.features,
            task_type=req.task_type,
            algorithm=req.algorithm,
            parameters=req.parameters,
            test_size=req.test_size,
            random_state=req.random_state,
            cv_folds=req.cv_folds,
            tune_hyperparameters=req.tune_hyperparameters
        )
        
        # AI interpretation
        ai_interp = await interpret_model_experiment(result, req.algorithm, req.target_column)
        result["ai_interpretation"] = ai_interp
        
        return {"success": True, "result": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/{dataset_id}/compare")
async def compare_multiple_models(dataset_id: str, req: MultiTrainRequest):
    """Trains multiple algorithms on the exact same train/test split to build an empirical leaderboard."""
    try:
        results = []
        for algo in req.algorithms[:4]: # limit to 4 for snappy response
            try:
                res = train_and_evaluate_model(
                    dataset_id=dataset_id,
                    target_column=req.target_column,
                    features=req.features,
                    task_type=req.task_type,
                    algorithm=algo,
                    test_size=req.test_size,
                    random_state=req.random_state,
                    cv_folds=3,
                    tune_hyperparameters=False
                )
                results.append(res)
            except Exception as e:
                pass
                
        # Determine best model
        primary_metric = "f1_score" if req.task_type == "classification" else "r2"
        best_model = None
        if results:
            best_model = max(results, key=lambda x: x["metrics"].get(primary_metric, -999))
            
        return {
            "success": True,
            "models_trained": len(results),
            "leaderboard": results,
            "best_model_id": best_model["experiment_id"] if best_model else None,
            "primary_metric": primary_metric
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/{dataset_id}/experiments")
def get_experiments(dataset_id: str):
    """Lists all historical machine learning experiments for this dataset."""
    try:
        experiments = list_ml_experiments(dataset_id)
        return {"experiments": experiments}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
