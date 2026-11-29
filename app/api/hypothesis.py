import uuid
import json
from datetime import datetime
from typing import Optional, List, Dict, Any
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.services.data_loader import get_dataset_df
from app.services.hypothesis_generator import generate_hypotheses_from_columns, generate_ai_hypotheses
from app.services.hypothesis_tester import run_hypothesis_test, generate_scientific_ai_interpretation
from app.services.gemini_service import get_genai_client, interpret_hypothesis_test
from app.database import get_connection

router = APIRouter(prefix="", tags=["Hypothesis Lab"])

class RunTestRequest(BaseModel):
    hypothesis_title: str
    research_question: Optional[str] = None
    h0: str
    h1: str
    test_method: str
    independent_var: Optional[str] = None
    dependent_var: Optional[str] = None
    group_var: Optional[str] = None
    significance_level: float = 0.05

@router.post("/{dataset_id}/generate")
async def generate_hypotheses(dataset_id: str):
    """Automatically analyzes dataset columns and formulates testable scientific hypotheses."""
    try:
        df, meta = get_dataset_df(dataset_id)
        client = get_genai_client()
        hypotheses = await generate_ai_hypotheses(df, client)
        return {"success": True, "hypotheses": hypotheses}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/{dataset_id}/test")
async def execute_test(dataset_id: str, req: RunTestRequest):
    """Executes chosen statistical test with SciPy/Statsmodels, checks assumptions, and generates AI interpretation."""
    try:
        df, meta = get_dataset_df(dataset_id)
        
        # 1. Run actual Python statistical test
        test_result = run_hypothesis_test(
            df=df,
            test_method=req.test_method,
            independent_var=req.independent_var,
            dependent_var=req.dependent_var,
            group_var=req.group_var,
            alpha=req.significance_level
        )
        
        # 2. Generate grounded interpretation (via Gemini or statistical rules)
        ai_interp = await interpret_hypothesis_test(test_result, req.hypothesis_title)
        if not ai_interp:
            ai_interp = generate_scientific_ai_interpretation(test_result, req.dict())
            
        test_result["ai_interpretation"] = ai_interp
        test_result["research_question"] = req.research_question or req.hypothesis_title
        test_result["h0"] = req.h0
        test_result["h1"] = req.h1
        
        # 3. Save experiment in database
        exp_id = f"hyp_exp_{uuid.uuid4().hex[:10]}"
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute("""
        INSERT INTO hypothesis_experiments (
            id, dataset_id, version_id, hypothesis_title, research_question, h0, h1,
            independent_var, dependent_var, group_var, test_method, significance_level,
            test_statistic, p_value, decision, effect_size, assumptions_checked,
            ai_interpretation, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            exp_id,
            dataset_id,
            meta.get("current_version_id"),
            req.hypothesis_title,
            req.research_question or "",
            req.h0,
            req.h1,
            req.independent_var or "",
            req.dependent_var or "",
            req.group_var or "",
            req.test_method,
            req.significance_level,
            test_result.get("test_statistic"),
            test_result.get("p_value"),
            test_result.get("decision"),
            json.dumps(test_result.get("effect_size", {})),
            json.dumps(test_result.get("assumptions", [])),
            ai_interp,
            datetime.utcnow().isoformat()
        ))
        conn.commit()
        conn.close()
        
        test_result["experiment_id"] = exp_id
        return {"success": True, "result": test_result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/{dataset_id}/history")
def get_hypothesis_history(dataset_id: str):
    """Retrieves all previously tested statistical hypothesis experiments for this dataset."""
    try:
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM hypothesis_experiments WHERE dataset_id = ? ORDER BY created_at DESC", (dataset_id,))
        rows = cursor.fetchall()
        conn.close()
        
        experiments = []
        for r in rows:
            experiments.append({
                "id": r["id"],
                "hypothesis_title": r["hypothesis_title"],
                "research_question": r["research_question"],
                "h0": r["h0"],
                "h1": r["h1"],
                "independent_var": r["independent_var"],
                "dependent_var": r["dependent_var"],
                "group_var": r["group_var"],
                "test_method": r["test_method"],
                "significance_level": r["significance_level"],
                "test_statistic": r["test_statistic"],
                "p_value": r["p_value"],
                "decision": r["decision"],
                "effect_size": json.loads(r["effect_size"]) if r["effect_size"] else {},
                "assumptions_checked": json.loads(r["assumptions_checked"]) if r["assumptions_checked"] else [],
                "ai_interpretation": r["ai_interpretation"],
                "created_at": r["created_at"]
            })
        return {"experiments": experiments}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
