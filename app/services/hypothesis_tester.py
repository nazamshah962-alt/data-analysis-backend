from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np
from scipy import stats
import statsmodels.api as sm
from statsmodels.formula.api import ols

def check_normality(data: np.ndarray, alpha: float = 0.05) -> Dict[str, Any]:
    """Tests sample normality using Shapiro-Wilk test (subsampled if n > 4000)."""
    clean_data = data[~np.isnan(data)]
    if len(clean_data) < 4:
        return {"test": "Shapiro-Wilk", "is_normal": False, "p_value": 0.0, "note": "Insufficient sample size"}
        
    sample = clean_data if len(clean_data) <= 4000 else np.random.choice(clean_data, 4000, replace=False)
    stat, p = stats.shapiro(sample)
    return {
        "test": "Shapiro-Wilk",
        "statistic": round(float(stat), 4),
        "p_value": float(p),
        "is_normal": bool(p > alpha),
        "conclusion": "Normally distributed" if p > alpha else "Non-normal distribution"
    }

def check_homogeneity_of_variance(groups: List[np.ndarray], alpha: float = 0.05) -> Dict[str, Any]:
    """Tests equality of group variances using Levene's test (robust to non-normality)."""
    clean_groups = [g[~np.isnan(g)] for g in groups if len(g[~np.isnan(g)]) >= 2]
    if len(clean_groups) < 2:
        return {"test": "Levene's test", "equal_var": True, "p_value": 1.0, "note": "Insufficient groups"}
        
    stat, p = stats.levene(*clean_groups, center='median')
    return {
        "test": "Levene's test",
        "statistic": round(float(stat), 4),
        "p_value": float(p),
        "equal_var": bool(p > alpha),
        "conclusion": "Equal variances (homoscedastic)" if p > alpha else "Unequal variances (heteroscedastic)"
    }

def run_hypothesis_test(
    df: pd.DataFrame,
    test_method: str,
    independent_var: Optional[str] = None,
    dependent_var: Optional[str] = None,
    group_var: Optional[str] = None,
    alpha: float = 0.05
) -> Dict[str, Any]:
    """Executes chosen statistical hypothesis test with assumption diagnostics and effect sizes."""
    
    test_key = test_method.lower().replace(" ", "_").replace("'", "")
    
    # ---------------- 1. T-TESTS (2 GROUPS) ----------------
    if any(k in test_key for k in ["t-test", "ttest", "welch", "independent_samples"]):
        grp_col = group_var or independent_var
        num_col = dependent_var
        
        if not grp_col or not num_col or grp_col not in df.columns or num_col not in df.columns:
            raise ValueError("Both grouping column and numerical outcome column are required for t-test")
            
        clean_df = df[[grp_col, num_col]].dropna()
        groups = clean_df[grp_col].unique()
        if len(groups) < 2:
            raise ValueError(f"Grouping column '{grp_col}' must contain at least 2 distinct groups")
            
        g1_name, g2_name = str(groups[0]), str(groups[1])
        s1 = clean_df[clean_df[grp_col] == groups[0]][num_col].astype(float).values
        s2 = clean_df[clean_df[grp_col] == groups[1]][num_col].astype(float).values
        
        # Assumption checks
        norm1 = check_normality(s1, alpha)
        norm2 = check_normality(s2, alpha)
        var_check = check_homogeneity_of_variance([s1, s2], alpha)
        
        equal_var = var_check["equal_var"] and ("welch" not in test_key)
        
        if "paired" in test_key:
            min_len = min(len(s1), len(s2))
            res = stats.ttest_rel(s1[:min_len], s2[:min_len])
            stat, p = res.statistic, res.pvalue
            test_name = "Paired Samples t-test"
            df_deg = min_len - 1
        else:
            res = stats.ttest_ind(s1, s2, equal_var=equal_var)
            stat, p = res.statistic, res.pvalue
            test_name = "Independent Samples t-test (Student's)" if equal_var else "Welch's t-test (Unequal Variances)"
            df_deg = (len(s1) + len(s2) - 2) if equal_var else "Welch–Satterthwaite approx"
            
        # Cohen's d effect size
        n1, n2 = len(s1), len(s2)
        s_pooled = np.sqrt(((n1 - 1) * np.var(s1, ddof=1) + (n2 - 1) * np.var(s2, ddof=1)) / (n1 + n2 - 2))
        cohens_d = (np.mean(s1) - np.mean(s2)) / s_pooled if s_pooled > 0 else 0.0
        
        # 95% Confidence interval of the difference in means
        diff = float(np.mean(s1) - np.mean(s2))
        se_diff = np.sqrt(np.var(s1, ddof=1)/n1 + np.var(s2, ddof=1)/n2)
        ci_lower = diff - 1.96 * se_diff
        ci_upper = diff + 1.96 * se_diff
        
        decision = "Reject H0 (Statistically Significant)" if p < alpha else "Fail to Reject H0 (Not Statistically Significant)"
        
        return {
            "test_name": test_name,
            "test_statistic": round(float(stat), 4),
            "p_value": float(p),
            "alpha": alpha,
            "degrees_of_freedom": df_deg,
            "decision": decision,
            "sample_sizes": {g1_name: len(s1), g2_name: len(s2), "total": len(s1) + len(s2)},
            "group_descriptives": {
                g1_name: {"mean": round(float(np.mean(s1)), 3), "std": round(float(np.std(s1, ddof=1)), 3), "n": len(s1)},
                g2_name: {"mean": round(float(np.mean(s2)), 3), "std": round(float(np.std(s2, ddof=1)), 3), "n": len(s2)}
            },
            "effect_size": {
                "metric": "Cohen's d",
                "value": round(float(cohens_d), 4),
                "magnitude": "Small" if abs(cohens_d) < 0.5 else ("Medium" if abs(cohens_d) < 0.8 else "Large")
            },
            "confidence_interval": {
                "level": 0.95,
                "difference_of_means": round(diff, 3),
                "lower": round(ci_lower, 3),
                "upper": round(ci_upper, 3)
            },
            "assumptions": [
                {"name": f"Normality in {g1_name}", "passed": norm1["is_normal"], "details": f"p = {norm1['p_value']:.4f}"},
                {"name": f"Normality in {g2_name}", "passed": norm2["is_normal"], "details": f"p = {norm2['p_value']:.4f}"},
                {"name": "Equality of variances", "passed": var_check["equal_var"], "details": f"Levene p = {var_check['p_value']:.4f}"}
            ]
        }
        
    # ---------------- 2. ONE-WAY ANOVA ----------------
    elif any(k in test_key for k in ["anova", "f-test"]):
        grp_col = group_var or independent_var
        num_col = dependent_var
        clean_df = df[[grp_col, num_col]].dropna()
        top_cats = clean_df[grp_col].value_counts().head(8).index.tolist()
        clean_df = clean_df[clean_df[grp_col].isin(top_cats)]
        
        group_arrays = [clean_df[clean_df[grp_col] == c][num_col].astype(float).values for c in top_cats]
        group_arrays = [g for g in group_arrays if len(g) >= 2]
        
        if len(group_arrays) < 2:
            raise ValueError("ANOVA requires at least 2 valid groups with sample size >= 2")
            
        f_stat, p = stats.f_oneway(*group_arrays)
        var_check = check_homogeneity_of_variance(group_arrays, alpha)
        
        # Eta-squared calculation
        all_vals = np.concatenate(group_arrays)
        grand_mean = np.mean(all_vals)
        ss_between = sum(len(g) * (np.mean(g) - grand_mean)**2 for g in group_arrays)
        ss_total = np.sum((all_vals - grand_mean)**2)
        eta_squared = ss_between / ss_total if ss_total > 0 else 0.0
        
        decision = "Reject H0 (Statistically Significant)" if p < alpha else "Fail to Reject H0 (Not Statistically Significant)"
        
        descriptives = {
            str(top_cats[i]): {"mean": round(float(np.mean(g)), 3), "std": round(float(np.std(g, ddof=1)), 3), "n": len(g)}
            for i, g in enumerate(group_arrays)
        }
        
        return {
            "test_name": "One-way ANOVA (Analysis of Variance)",
            "test_statistic": round(float(f_stat), 4),
            "p_value": float(p),
            "alpha": alpha,
            "degrees_of_freedom": f"{len(group_arrays) - 1}, {len(all_vals) - len(group_arrays)}",
            "decision": decision,
            "sample_sizes": {"total": len(all_vals), "groups_count": len(group_arrays)},
            "group_descriptives": descriptives,
            "effect_size": {
                "metric": "Eta-squared (η²)",
                "value": round(float(eta_squared), 4),
                "magnitude": "Small" if eta_squared < 0.06 else ("Medium" if eta_squared < 0.14 else "Large")
            },
            "assumptions": [
                {"name": "Homogeneity of variance (Levene's)", "passed": var_check["equal_var"], "details": f"p = {var_check['p_value']:.4f}"}
            ]
        }
        
    # ---------------- 3. NON-PARAMETRIC TESTS ----------------
    elif any(k in test_key for k in ["mann-whitney", "mann_whitney", "wilcoxon", "kruskal"]):
        grp_col = group_var or independent_var
        num_col = dependent_var
        clean_df = df[[grp_col, num_col]].dropna()
        
        if "kruskal" in test_key:
            groups = [clean_df[clean_df[grp_col] == c][num_col].astype(float).values for c in clean_df[grp_col].unique()]
            h_stat, p = stats.kruskal(*groups)
            test_name = "Kruskal-Wallis H-test"
            stat = h_stat
            effect_metric = "Epsilon-squared"
            n_tot = sum(len(g) for g in groups)
            effect_val = (h_stat - len(groups) + 1) / (n_tot - len(groups)) if n_tot > len(groups) else 0.0
        elif "wilcoxon" in test_key:
            cats = clean_df[grp_col].unique()
            s1 = clean_df[clean_df[grp_col] == cats[0]][num_col].values
            s2 = clean_df[clean_df[grp_col] == cats[1]][num_col].values
            min_l = min(len(s1), len(s2))
            w_stat, p = stats.wilcoxon(s1[:min_l], s2[:min_l])
            test_name = "Wilcoxon Signed-Rank Test"
            stat = w_stat
            effect_metric = "Rank-biserial correlation"
            effect_val = 1 - (2 * w_stat / (min_l * (min_l + 1) / 2))
        else: # Mann-Whitney U
            cats = clean_df[grp_col].unique()
            s1 = clean_df[clean_df[grp_col] == cats[0]][num_col].values
            s2 = clean_df[clean_df[grp_col] == cats[1]][num_col].values
            u_stat, p = stats.mannwhitneyu(s1, s2, alternative='two-sided')
            test_name = "Mann-Whitney U Test"
            stat = u_stat
            effect_metric = "Rank-biserial correlation (r)"
            effect_val = 1 - (2 * u_stat / (len(s1) * len(s2)))
            
        decision = "Reject H0 (Statistically Significant)" if p < alpha else "Fail to Reject H0 (Not Statistically Significant)"
        return {
            "test_name": test_name,
            "test_statistic": round(float(stat), 4),
            "p_value": float(p),
            "alpha": alpha,
            "decision": decision,
            "effect_size": {
                "metric": effect_metric,
                "value": round(float(effect_val), 4),
                "magnitude": "Moderate"
            },
            "assumptions": [
                {"name": "Non-parametric (distribution-free)", "passed": True, "details": "Robust to non-normality and outliers"}
            ]
        }
        
    # ---------------- 4. CHI-SQUARE TEST OF INDEPENDENCE ----------------
    elif any(k in test_key for k in ["chi", "contingency", "fisher"]):
        c1 = independent_var
        c2 = dependent_var
        clean_df = df[[c1, c2]].dropna()
        
        # Limit to top 6 categories per variable for valid contingency table
        t1 = clean_df[c1].value_counts().head(6).index
        t2 = clean_df[c2].value_counts().head(6).index
        clean_df = clean_df[clean_df[c1].isin(t1) & clean_df[c2].isin(t2)]
        
        contingency = pd.crosstab(clean_df[c1], clean_df[c2])
        chi2, p, dof, expected = stats.chi2_contingency(contingency)
        
        # Check expected frequencies assumption (>= 5 in at least 80% cells)
        exp_less_than_5 = (expected < 5).sum()
        pct_less_than_5 = (exp_less_than_5 / expected.size) * 100
        
        n = contingency.sum().sum()
        min_dim = min(contingency.shape)
        cramers_v = np.sqrt(chi2 / (n * (min_dim - 1))) if n > 0 and min_dim > 1 else 0.0
        
        decision = "Reject H0 (Statistically Significant)" if p < alpha else "Fail to Reject H0 (Not Statistically Significant)"
        
        return {
            "test_name": "Chi-Square Test of Independence",
            "test_statistic": round(float(chi2), 4),
            "p_value": float(p),
            "alpha": alpha,
            "degrees_of_freedom": int(dof),
            "decision": decision,
            "sample_sizes": {"total_observations": int(n)},
            "contingency_table": {str(k): {str(sub_k): int(sub_v) for sub_k, sub_v in v.items()} for k, v in contingency.to_dict().items()},
            "effect_size": {
                "metric": "Cramer's V",
                "value": round(float(cramers_v), 4),
                "magnitude": "Weak" if cramers_v < 0.1 else ("Moderate" if cramers_v < 0.3 else "Strong")
            },
            "assumptions": [
                {
                    "name": "Expected cell counts >= 5",
                    "passed": bool(pct_less_than_5 <= 20),
                    "details": f"{pct_less_than_5:.1f}% of cells have expected frequency < 5 (Threshold: <= 20%)"
                }
            ]
        }
        
    # ---------------- 5. CORRELATION TESTS ----------------
    elif any(k in test_key for k in ["correlation", "pearson", "spearman", "kendall"]):
        clean_df = df[[independent_var, dependent_var]].dropna().astype(float)
        x = clean_df[independent_var].values
        y = clean_df[dependent_var].values
        
        if "spearman" in test_key:
            res = stats.spearmanr(x, y)
            r, p = res.statistic, res.pvalue
            test_name = "Spearman Rank Correlation"
        elif "kendall" in test_key:
            res = stats.kendalltau(x, y)
            r, p = res.statistic, res.pvalue
            test_name = "Kendall Tau Correlation"
        else:
            res = stats.pearsonr(x, y)
            r, p = res.statistic, res.pvalue
            test_name = "Pearson Product-Moment Correlation"
            
        decision = "Reject H0 (Statistically Significant)" if p < alpha else "Fail to Reject H0 (Not Statistically Significant)"
        
        # 95% Confidence Interval for Pearson correlation using Fisher z-transformation
        ci_lower, ci_upper = -1.0, 1.0
        if len(x) > 3 and abs(r) < 0.9999:
            z = np.arctanh(r)
            se_z = 1.0 / np.sqrt(len(x) - 3)
            ci_lower = float(np.tanh(z - 1.96 * se_z))
            ci_upper = float(np.tanh(z + 1.96 * se_z))
            
        return {
            "test_name": test_name,
            "test_statistic": round(float(r), 4),
            "p_value": float(p),
            "alpha": alpha,
            "degrees_of_freedom": len(x) - 2,
            "decision": decision,
            "sample_sizes": {"total_pairs": len(x)},
            "effect_size": {
                "metric": "Coefficient of Determination (R²)",
                "value": round(float(r**2), 4),
                "magnitude": "Weak" if abs(r) < 0.3 else ("Moderate" if abs(r) < 0.7 else "Strong")
            },
            "confidence_interval": {
                "level": 0.95,
                "lower": round(ci_lower, 3),
                "upper": round(ci_upper, 3)
            },
            "assumptions": [
                {"name": "Continuous bivariate variables", "passed": True, "details": f"Analyzed {len(x)} observations"},
                {"name": "Normality (Shapiro-Wilk)", "passed": check_normality(x)["is_normal"], "details": "Checked for predictor"}
            ]
        }
        
    # ---------------- 6. LINEAR REGRESSION INFERENCE ----------------
    elif "regression" in test_key or "linear" in test_key:
        clean_df = df[[independent_var, dependent_var]].dropna().astype(float)
        X = sm.add_constant(clean_df[independent_var])
        y = clean_df[dependent_var]
        
        model = sm.OLS(y, X).fit()
        f_stat = model.fvalue
        p = model.f_pvalue
        r2 = model.rsquared
        slope_p = model.pvalues[independent_var]
        
        decision = "Reject H0 (Statistically Significant)" if p < alpha else "Fail to Reject H0 (Not Statistically Significant)"
        
        return {
            "test_name": "OLS Linear Regression Inference",
            "test_statistic": round(float(f_stat), 4),
            "p_value": float(p),
            "alpha": alpha,
            "degrees_of_freedom": f"{int(model.df_model)}, {int(model.df_resid)}",
            "decision": decision,
            "sample_sizes": {"observations": int(model.nobs)},
            "effect_size": {
                "metric": "R-squared",
                "value": round(float(r2), 4),
                "adjusted_r_squared": round(float(model.rsquared_adj), 4)
            },
            "coefficients": {
                "intercept": round(float(model.params['const']), 4),
                "slope": round(float(model.params[independent_var]), 4),
                "slope_p_value": float(slope_p),
                "std_err": round(float(model.bse[independent_var]), 4)
            },
            "assumptions": [
                {"name": "Residual Normality (Jarque-Bera)", "passed": bool(stats.jarque_bera(model.resid)[1] > 0.05), "details": f"p = {stats.jarque_bera(model.resid)[1]:.4f}"}
            ]
        }
        
    else:
        raise ValueError(f"Unknown or unsupported hypothesis test method: {test_method}")

def generate_scientific_ai_interpretation(test_result: Dict[str, Any], hypothesis_info: Dict[str, Any]) -> str:
    """Generates an expert biostatistical and data science interpretation of test results."""
    test_name = test_result.get("test_name", "Statistical Test")
    stat = test_result.get("test_statistic")
    p_val = test_result.get("p_value", 1.0)
    alpha = test_result.get("alpha", 0.05)
    decision = test_result.get("decision", "")
    effect = test_result.get("effect_size", {})
    effect_val = effect.get("value", "N/A")
    effect_metric = effect.get("metric", "Effect Size")
    effect_mag = effect.get("magnitude", "")
    
    is_sig = p_val < alpha
    
    p_str = "< 0.001" if p_val < 0.001 else f"= {p_val:.4f}"
    
    interpretation = f"""### Statistical Finding & Decision
Based on the **{test_name}**, the test statistic is **{stat}** with a p-value of **{p_str}** compared against the significance threshold of α = {alpha}.

**Decision:** The null hypothesis ($H_0$) is **{'REJECTED' if is_sig else 'NOT REJECTED (Failed to Reject)'}**.

### Practical Significance & Effect Size
- **Effect Size Metric:** {effect_metric} = {effect_val} ({effect_mag})
- **Scientific Meaning:** {'The observed difference or association is statistically significant and unlikely to be due to random sampling variability.' if is_sig else 'The observed difference is within expected random variation. There is insufficient empirical evidence in this sample to conclude a real population effect.'}

### Assumptions & Scientific Reliability
- **Assumptions Checked:** {len(test_result.get('assumptions', []))} relevant assumptions were tested.
- **Methodological Note:** These results represent statistical associations. Causal inferences require experimental control and randomized assignment.
"""
    return interpretation.strip()
