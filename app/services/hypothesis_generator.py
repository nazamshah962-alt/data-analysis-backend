from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np
import json
from app.config import settings
from app.services.data_loader import detect_column_type

def generate_hypotheses_from_columns(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Analyzes real columns and generates scientifically sound, testable hypotheses."""
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() > 5]
    categorical_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c]) or df[c].nunique() <= 5]
    
    hypotheses = []
    
    # 1. Categorical (2 groups) vs Numerical (Means comparison / t-test)
    binary_cats = [c for c in categorical_cols if df[c].dropna().nunique() == 2]
    multi_cats = [c for c in categorical_cols if 3 <= df[c].dropna().nunique() <= 6]
    
    for cat in binary_cats[:2]:
        for num in numeric_cols[:2]:
            groups = df[cat].dropna().unique().tolist()
            hypotheses.append({
                "id": f"hyp_{len(hypotheses) + 1}",
                "title": f"Mean difference in {num} across {cat}",
                "research_question": f"Does the average {num} differ significantly between {groups[0]} and {groups[1]}?",
                "h0": f"The population mean of {num} is identical across {groups[0]} and {groups[1]} (μ1 = μ2).",
                "h1": f"There is a statistically significant difference in mean {num} between {groups[0]} and {groups[1]} (μ1 ≠ μ2).",
                "independent_var": cat,
                "dependent_var": num,
                "group_var": cat,
                "test_category": "comparing_means",
                "recommended_test": "Welch's t-test (or Independent Samples t-test)",
                "reason": f"{num} is a continuous numerical outcome and {cat} is a binary categorical factor with 2 independent groups.",
                "assumptions": ["Normality of distribution within each group", "Independence of observations", "Continuous measurement scale"],
                "columns_involved": [cat, num]
            })
            
    # 2. Categorical (3+ groups) vs Numerical (ANOVA / Kruskal-Wallis)
    for cat in multi_cats[:2]:
        for num in numeric_cols[:2]:
            if len(hypotheses) >= 5:
                break
            hypotheses.append({
                "id": f"hyp_{len(hypotheses) + 1}",
                "title": f"Variation in {num} across {cat} subgroups",
                "research_question": f"Does the distribution of {num} vary significantly across different categories of {cat}?",
                "h0": f"All category groups of {cat} share the same population mean of {num} (μ1 = μ2 = ... = μk).",
                "h1": f"At least one category of {cat} has a significantly different population mean of {num}.",
                "independent_var": cat,
                "dependent_var": num,
                "group_var": cat,
                "test_category": "comparing_means",
                "recommended_test": "One-way ANOVA (or Kruskal-Wallis if non-normal)",
                "reason": f"{cat} contains {df[cat].nunique()} discrete groups and {num} is a continuous dependent variable.",
                "assumptions": ["Normality within each category", "Homogeneity of variances (Levene's test)", "Independence of samples"],
                "columns_involved": [cat, num]
            })
            
    # 3. Categorical vs Categorical (Chi-square test of independence)
    if len(categorical_cols) >= 2:
        c1, c2 = categorical_cols[0], categorical_cols[1]
        hypotheses.append({
            "id": f"hyp_{len(hypotheses) + 1}",
            "title": f"Association between {c1} and {c2}",
            "research_question": f"Is there a statistically significant association between {c1} and {c2}?",
            "h0": f"{c1} and {c2} are independent in the population.",
            "h1": f"{c1} and {c2} are dependent and exhibit a significant association.",
            "independent_var": c1,
            "dependent_var": c2,
            "group_var": None,
            "test_category": "categorical_association",
            "recommended_test": "Chi-square Test of Independence",
            "reason": "Both variables are categorical, making a contingency table and chi-square test the standard statistical framework.",
            "assumptions": ["Expected frequency in each contingency cell is at least 5", "Independent observations"],
            "columns_involved": [c1, c2]
        })
        
    # 4. Numerical vs Numerical (Correlation & Regression inference)
    if len(numeric_cols) >= 2:
        n1, n2 = numeric_cols[0], numeric_cols[1]
        hypotheses.append({
            "id": f"hyp_{len(hypotheses) + 1}",
            "title": f"Linear correlation between {n1} and {n2}",
            "research_question": f"Is there a significant linear relationship between {n1} and {n2}?",
            "h0": f"The population correlation coefficient between {n1} and {n2} is zero (ρ = 0).",
            "h1": f"The population correlation coefficient between {n1} and {n2} is significantly different from zero (ρ ≠ 0).",
            "independent_var": n1,
            "dependent_var": n2,
            "group_var": None,
            "test_category": "correlation",
            "recommended_test": "Pearson Correlation (or Spearman Rank if non-linear)",
            "reason": f"Both {n1} and {n2} are continuous numerical variables suitable for bivariate association testing.",
            "assumptions": ["Bivariate normality", "Linear relationship", "Absence of extreme outliers"],
            "columns_involved": [n1, n2]
        })
        
    return hypotheses[:6]

async def generate_ai_hypotheses(df: pd.DataFrame, gemini_client=None) -> List[Dict[str, Any]]:
    """Generates testable hypotheses using Gemini AI with fallback to scientific rule engine."""
    # If Gemini is available and configured
    if gemini_client and settings.GEMINI_API_KEY:
        try:
            col_info = [{"name": c, "type": detect_column_type(df[c]), "unique": int(df[c].nunique()), "sample": df[c].dropna().head(3).tolist()} for c in df.columns]
            prompt = f"""
            You are a senior biostatistician and data scientist.
            Analyze these dataset columns: {json.dumps(col_info)}.
            Generate 5 rigorous, scientifically testable statistical hypotheses based ONLY on these exact column names.
            Return a JSON array of objects with keys:
            - title: short hypothesis name
            - research_question: question being investigated
            - h0: null hypothesis statement
            - h1: alternative hypothesis statement
            - independent_var: exact column name
            - dependent_var: exact column name
            - group_var: column name used for grouping or null
            - recommended_test: e.g. Independent samples t-test, Welch's t-test, One-way ANOVA, Mann-Whitney U, Chi-square test, Pearson correlation, OLS Linear Regression
            - reason: rationale for choosing this test
            - assumptions: list of required assumptions
            - columns_involved: list of exact column names involved
            Only return valid JSON array.
            """
            response = await gemini_client.models.generate_content(
                model=settings.GEMINI_MODEL,
                contents=prompt
            )
            text = response.text.strip()
            if text.startswith("```json"):
                text = text[7:-3].strip()
            elif text.startswith("```"):
                text = text[3:-3].strip()
            return json.loads(text)
        except Exception:
            # Graceful fallback to rule-based generator
            pass
            
    return generate_hypotheses_from_columns(df)
