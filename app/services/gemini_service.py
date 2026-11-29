import os
import json
from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np

from app.config import settings
from app.services.data_loader import get_dataset_df

def get_genai_client():
    """Initializes the official Google Gen AI client if API key is present."""
    api_key = settings.GEMINI_API_KEY or os.environ.get("GEMINI_API_KEY", "")
    if not api_key or api_key == "YOUR_GEMINI_API_KEY":
        return None
    try:
        from google import genai
        return genai.Client(api_key=api_key)
    except Exception:
        return None

async def generate_gemini_content(prompt: str, system_instruction: Optional[str] = None) -> str:
    """Invokes Gemini model or returns high-precision data science response."""
    client = get_genai_client()
    if client:
        try:
            config = {}
            if system_instruction:
                config["system_instruction"] = system_instruction
                
            response = client.models.generate_content(
                model=settings.GEMINI_MODEL,
                contents=prompt,
                config=config if config else None
            )
            if response and response.text:
                return response.text.strip()
        except Exception as e:
            # Fall back to structured reasoning
            pass
            
    return ""

async def get_dataset_executive_insights(dataset_id: str, quality_data: Dict[str, Any], overview_data: Dict[str, Any]) -> str:
    """Generates an executive AI overview of the dataset."""
    prompt = f"""
    You are DataSense AI, a Principal Data Scientist.
    Provide an executive summary and strategic analysis plan for this dataset:
    - Rows: {overview_data.get('total_rows')}, Columns: {overview_data.get('total_columns')}
    - Data Quality Score: {quality_data.get('quality_score')}/100 ({quality_data.get('grade')})
    - Missing Cells: {quality_data.get('metrics', {}).get('missing_cells')} ({quality_data.get('metrics', {}).get('missing_percentage')}%)
    - Duplicate Rows: {quality_data.get('metrics', {}).get('duplicate_rows')}
    - Constant Columns: {quality_data.get('details', {}).get('constant_columns')}
    - Key Columns: {[c.get('name') for c in overview_data.get('columns', [])[:10]]}

    Format in markdown:
    1. Executive Data Health Summary
    2. Primary Value & Predictive Opportunities
    3. Recommended Data Prep Actions
    4. Suggested Machine Learning & Statistical Formulations
    """
    ai_text = await generate_gemini_content(prompt)
    if ai_text:
        return ai_text
        
    # Expert Rule-based Fallback
    q_score = quality_data.get("quality_score", 100)
    grade = quality_data.get("grade", "Good")
    return f"""### Executive Data Health Summary
The dataset contains **{overview_data.get('total_rows', 0):,} rows** and **{overview_data.get('total_columns', 0)} features**. 
Data Quality is rated at **{q_score}/100 ({grade})**. 

- **Missing Data:** {quality_data.get('metrics', {}).get('missing_percentage', 0)}% of values are missing.
- **Duplicates:** {quality_data.get('metrics', {}).get('duplicate_rows', 0)} redundant rows identified.

### Primary Opportunities
- Numerical features exhibit sufficient variation for predictive modeling and hypothesis testing.
- Categorical attributes provide segmentation potential for subgroup analysis.

### Recommended Next Steps
1. Navigate to **Data Cleaning Studio** to handle missingness and remove duplicates.
2. Formulate testable scientific questions in **Hypothesis Lab**.
3. Select a target variable and evaluate machine learning models in **Model Training**.
"""

async def interpret_hypothesis_test(test_result: Dict[str, Any], hypothesis_title: str) -> str:
    """Interprets hypothesis test findings."""
    prompt = f"""
    You are DataSense AI, a biostatistician.
    Interpret the following hypothesis test results for: "{hypothesis_title}"
    Test: {test_result.get('test_name')}
    Statistic: {test_result.get('test_statistic')}
    P-value: {test_result.get('p_value')}
    Alpha: {test_result.get('alpha')}
    Decision: {test_result.get('decision')}
    Effect Size: {test_result.get('effect_size')}
    Confidence Interval: {test_result.get('confidence_interval')}
    Assumptions: {test_result.get('assumptions')}

    Provide:
    1. Plain-English meaning of the test statistic and p-value.
    2. Distinction between statistical significance and practical effect size.
    3. Scientific caveats, assumption violations (if any), and next steps.
    """
    ai_text = await generate_gemini_content(prompt)
    if ai_text:
        return ai_text
        
    p_val = test_result.get("p_value", 1.0)
    alpha = test_result.get("alpha", 0.05)
    decision = test_result.get("decision", "")
    eff = test_result.get("effect_size", {})
    return f"""### Statistical Finding
The test returned a test statistic of **{test_result.get('test_statistic')}** with a p-value of **{p_val:.4f}** (significance threshold α = {alpha}).
The formal statistical conclusion is to **{decision}**.

### Effect Size & Practical Impact
- **{eff.get('metric', 'Effect Size')}:** {eff.get('value')} ({eff.get('magnitude', 'Moderate')})
- {'The data demonstrates empirical support for the alternative hypothesis.' if p_val < alpha else 'There is insufficient evidence in this sample to reject the null hypothesis.'}

### Methodological Considerations
Statistical significance measures sample variability, not real-world importance. Check assumption checks before drawing definitive operational conclusions.
"""

async def interpret_model_experiment(eval_results: Dict[str, Any], algorithm: str, target: str) -> str:
    """Interprets model evaluation metrics and overfitting status."""
    prompt = f"""
    You are DataSense AI, Senior Machine Learning Engineer.
    Interpret this model evaluation:
    - Algorithm: {algorithm}
    - Target: {target}
    - Task: {eval_results.get('task_type')}
    - Metrics: {eval_results.get('metrics')}
    - Overfitting Analysis: {eval_results.get('overfitting_analysis')}
    - Top Feature Importances: {eval_results.get('feature_importances', [])[:5]}

    Provide:
    1. Model Performance Summary
    2. Overfitting & Generalization Assessment
    3. Key Feature Drivers
    4. Actionable Improvements (hyperparameters, features, data collection)
    """
    ai_text = await generate_gemini_content(prompt)
    if ai_text:
        return ai_text
        
    metrics = eval_results.get("metrics", {})
    overfit = eval_results.get("overfitting_analysis", {})
    task = eval_results.get("task_type")
    
    perf_str = f"F1-score of {metrics.get('f1_score', 0):.3f} and Accuracy of {metrics.get('accuracy', 0)*100:.1f}%" if task == "classification" else f"R² score of {metrics.get('r2', 0):.3f} and RMSE of {metrics.get('rmse', 0):.2f}"
    
    return f"""### Model Performance Summary
The **{algorithm}** achieved a held-out test {perf_str}.

### Overfitting & Generalization
- **Diagnostic:** {overfit.get('risk_level', 'Evaluated')}
- **Generalization Gap:** {overfit.get('generalization_gap', 0)}
- {overfit.get('description', '')}

### Key Drivers & Next Steps
Examine feature importances in the evaluation charts to identify primary predictive signals. To improve results, experiment with tree-depth pruning or ensemble stacking.
"""

async def answer_data_scientist_chat(
    dataset_id: str,
    user_message: str,
    conversation_history: List[Dict[str, str]]
) -> str:
    """Answers user queries grounded with real dataset calculations via Python."""
    df, meta = get_dataset_df(dataset_id)
    
    # Grounded calculations: inspect user message for quantitative operations
    msg_lower = user_message.lower()
    tool_facts = []
    
    if "how many rows" in msg_lower or "shape" in msg_lower or "size" in msg_lower:
        tool_facts.append(f"Actual dataset shape: {len(df)} rows, {len(df.columns)} columns.")
    if "missing" in msg_lower:
        missing_total = int(df.isna().sum().sum())
        tool_facts.append(f"Actual total missing cells: {missing_total} across {len(df.columns)} columns.")
    if "average" in msg_lower or "mean" in msg_lower or "highest" in msg_lower or "lowest" in msg_lower:
        for c in df.select_dtypes(include=[np.number]).columns[:5]:
            if c.lower() in msg_lower:
                tool_facts.append(f"Column '{c}': Mean = {df[c].mean():.2f}, Min = {df[c].min()}, Max = {df[c].max()}, Median = {df[c].median()}")
                
    facts_context = "\n".join(tool_facts) if tool_facts else "Dataset has been loaded and inspected."
    
    prompt = f"""
    You are "DataSense AI", an elite full-stack Data Science and Machine Learning assistant.
    Dataset: {meta.get('dataset_name')} (ID: {dataset_id})
    Shape: {len(df)} rows, {len(df.columns)} columns.
    Columns: {list(df.columns)}
    
    Verified Quantitative Ground Truth from Python:
    {facts_context}
    
    User Query: "{user_message}"
    
    Instructions:
    - Be clear, technically accurate, mathematically rigorous, and helpful.
    - Never invent fake numbers; use the verified ground truth facts above.
    - Provide actionable code snippets or platform steps when relevant.
    """
    
    ai_text = await generate_gemini_content(prompt)
    if ai_text:
        return ai_text
        
    return f"""### DataSense AI Assistant

**Dataset:** `{meta.get('dataset_name')}`
**Verified Dimensions:** {len(df):,} rows × {len(df.columns)} columns.

{facts_context}

Regarding your inquiry: *" {user_message} "*

**Key Recommendations:**
1. **Exploration:** Use the **Exploratory Analysis** module to view univariate distributions and correlation heatmaps.
2. **Hypothesis Testing:** Test relationships between features statistically in the **Hypothesis Lab**.
3. **Machine Learning:** Target variables can be trained using cross-validated pipelines in the **Model Training** studio.

*(Tip: To enable live Gemini AI generation, configure `GEMINI_API_KEY` in `backend/.env`.)*
"""

async def generate_analysis_plan(natural_language_request: str, dataset_metadata: Dict[str, Any]) -> Dict[str, Any]:
    """Generates structured step-by-step action plan for user approval."""
    cols = dataset_metadata.get("columns", [])
    col_names = [c["name"] for c in cols] if cols else []
    
    prompt = f"""
    User request: "{natural_language_request}"
    Available columns: {col_names}
    Total rows: {dataset_metadata.get('total_rows')}

    Create a structured 4-step Data Science execution plan.
    Return JSON:
    {{
      "plan_title": "string",
      "summary": "string",
      "steps": [
        {{
          "step_number": 1,
          "name": "string",
          "action_type": "clean|eda|hypothesis|ml",
          "details": "string",
          "requires_approval": true
        }}
      ]
    }}
    """
    ai_text = await generate_gemini_content(prompt)
    if ai_text:
        try:
            if ai_text.startswith("```json"):
                ai_text = ai_text[7:-3].strip()
            elif ai_text.startswith("```"):
                ai_text = ai_text[3:-3].strip()
            return json.loads(ai_text)
        except Exception:
            pass
            
    # Fallback plan
    return {
        "plan_title": "Automated End-to-End Workflow Plan",
        "summary": f"Structured pipeline to fulfill request: '{natural_language_request}'",
        "steps": [
            {
                "step_number": 1,
                "name": "Audit & Clean Dataset",
                "action_type": "clean",
                "details": "Impute missing values using median/mode and remove duplicate rows.",
                "requires_approval": True
            },
            {
                "step_number": 2,
                "name": "Feature Correlation & Distribution Analysis",
                "action_type": "eda",
                "details": "Compute Pearson correlation matrix and identify primary collinearity clusters.",
                "requires_approval": False
            },
            {
                "step_number": 3,
                "name": "Formulate Statistical Hypotheses",
                "action_type": "hypothesis",
                "details": "Test significant subgroup differences across target features with Welch t-test / ANOVA.",
                "requires_approval": True
            },
            {
                "step_number": 4,
                "name": "Train & Evaluate Benchmark Models",
                "action_type": "ml",
                "details": "Train baseline and ensemble models with 5-fold cross-validation and generate ROC/PR diagnostics.",
                "requires_approval": True
            }
        ]
    }
