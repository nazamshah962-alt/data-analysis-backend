from typing import List, Dict, Any, Optional
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.services.data_loader import get_dataset_df, get_column_summaries
from app.services.data_quality import compute_data_quality
from app.services.gemini_service import (
    get_dataset_executive_insights,
    interpret_hypothesis_test,
    interpret_model_experiment,
    answer_data_scientist_chat,
    generate_analysis_plan
)

router = APIRouter(prefix="", tags=["AI Data Scientist"])

class ChatRequest(BaseModel):
    message: str
    conversation_history: Optional[List[Dict[str, str]]] = None

class InterpretHypothesisRequest(BaseModel):
    hypothesis_title: str
    test_result: Dict[str, Any]

class InterpretModelRequest(BaseModel):
    algorithm: str
    target_column: str
    eval_result: Dict[str, Any]

class PlanRequest(BaseModel):
    natural_language_request: str

@router.post("/{dataset_id}/insights")
async def get_insights(dataset_id: str):
    """Generates an executive overview and analytical opportunities via DataSense AI."""
    try:
        df, meta = get_dataset_df(dataset_id)
        quality = compute_data_quality(df)
        cols_meta = get_column_summaries(df)
        overview = {"total_rows": len(df), "total_columns": len(df.columns), "columns": cols_meta}
        
        insights = await get_dataset_executive_insights(dataset_id, quality, overview)
        return {"success": True, "insights": insights}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/{dataset_id}/chat")
async def chat_with_ai(dataset_id: str, req: ChatRequest):
    """Answers user queries grounded in verified quantitative calculations executed in Python."""
    try:
        reply = await answer_data_scientist_chat(
            dataset_id=dataset_id,
            user_message=req.message,
            conversation_history=req.conversation_history or []
        )
        return {"success": True, "reply": reply}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/{dataset_id}/interpret-hypothesis")
async def interpret_hypothesis(dataset_id: str, req: InterpretHypothesisRequest):
    """Generates natural language biostatistical explanation of test results."""
    try:
        interp = await interpret_hypothesis_test(req.test_result, req.hypothesis_title)
        return {"success": True, "interpretation": interp}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/{dataset_id}/interpret-model")
async def interpret_model(dataset_id: str, req: InterpretModelRequest):
    """Generates machine learning diagnostic explanation of model performance and overfitting."""
    try:
        interp = await interpret_model_experiment(req.eval_result, req.algorithm, req.target_column)
        return {"success": True, "interpretation": interp}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/{dataset_id}/analysis-plan")
async def create_plan(dataset_id: str, req: PlanRequest):
    """Parses natural-language user intent into a 4-step actionable data science pipeline."""
    try:
        df, meta = get_dataset_df(dataset_id)
        cols_meta = get_column_summaries(df)
        metadata = {"total_rows": len(df), "columns": cols_meta}
        plan = await generate_analysis_plan(req.natural_language_request, metadata)
        return {"success": True, "plan": plan}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
