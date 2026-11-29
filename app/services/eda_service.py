from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

def calculate_univariate_numerical(series: pd.Series, bins: int = 15) -> Dict[str, Any]:
    """Computes comprehensive univariate distribution metrics for a numerical column."""
    clean_s = series.dropna().astype(float)
    if len(clean_s) == 0:
        return {"error": "Column has no valid numeric values"}
        
    counts, bin_edges = np.histogram(clean_s, bins=bins)
    bin_labels = [f"{round(bin_edges[i], 1)} - {round(bin_edges[i+1], 1)}" for i in range(len(counts))]
    histogram_data = [{"bin": bin_labels[i], "count": int(counts[i]), "start": float(bin_edges[i]), "end": float(bin_edges[i+1])} for i in range(len(counts))]
    
    # KDE estimation (50 points)
    kde_points = []
    if len(clean_s) > 3 and clean_s.std() > 0:
        try:
            kde = stats.gaussian_kde(clean_s)
            x_grid = np.linspace(clean_s.min(), clean_s.max(), 50)
            y_dens = kde(x_grid)
            kde_points = [{"x": round(float(x), 3), "density": round(float(y), 5)} for x, y in zip(x_grid, y_dens)]
        except Exception:
            pass
            
    # Boxplot metrics
    q25 = float(clean_s.quantile(0.25))
    median = float(clean_s.median())
    q75 = float(clean_s.quantile(0.75))
    iqr = q75 - q25
    lower_whisker = float(max(clean_s.min(), q25 - 1.5 * iqr))
    upper_whisker = float(min(clean_s.max(), q75 + 1.5 * iqr))
    outliers = clean_s[(clean_s < lower_whisker) | (clean_s > upper_whisker)].tolist()
    
    # Mode calculation
    mode_series = clean_s.mode()
    mode_val = float(mode_series.iloc[0]) if not mode_series.empty else median
    
    return {
        "summary": {
            "count": int(len(clean_s)),
            "null_count": int(series.isna().sum()),
            "mean": round(float(clean_s.mean()), 3),
            "median": round(median, 3),
            "mode": round(mode_val, 3),
            "std": round(float(clean_s.std()), 3) if len(clean_s) > 1 else 0.0,
            "variance": round(float(clean_s.var()), 3) if len(clean_s) > 1 else 0.0,
            "min": round(float(clean_s.min()), 3),
            "max": round(float(clean_s.max()), 3),
            "q25": round(q25, 3),
            "q75": round(q75, 3),
            "iqr": round(iqr, 3),
            "skewness": round(float(clean_s.skew()), 3) if len(clean_s) > 2 else 0.0,
            "kurtosis": round(float(clean_s.kurtosis()), 3) if len(clean_s) > 3 else 0.0
        },
        "histogram": histogram_data,
        "kde": kde_points,
        "boxplot": {
            "min": round(float(clean_s.min()), 3),
            "lower_whisker": round(lower_whisker, 3),
            "q25": round(q25, 3),
            "median": round(median, 3),
            "q75": round(q75, 3),
            "upper_whisker": round(upper_whisker, 3),
            "max": round(float(clean_s.max()), 3),
            "outlier_count": len(outliers),
            "sample_outliers": [round(float(x), 3) for x in outliers[:15]]
        }
    }

def calculate_univariate_categorical(series: pd.Series, top_n: int = 12) -> Dict[str, Any]:
    """Computes category counts, percentages, and frequency distributions."""
    total_non_null = series.dropna().count()
    if total_non_null == 0:
        return {"error": "Column contains no values"}
        
    counts = series.value_counts(dropna=False)
    categories = []
    
    for idx, (cat, cnt) in enumerate(counts.head(top_n).items()):
        name = "Missing / NaN" if pd.isna(cat) else str(cat)
        pct = round((cnt / total_non_null) * 100, 2)
        categories.append({"category": name, "count": int(cnt), "percentage": pct})
        
    if len(counts) > top_n:
        other_cnt = int(counts.iloc[top_n:].sum())
        categories.append({
            "category": f"Other ({len(counts) - top_n} categories)",
            "count": other_cnt,
            "percentage": round((other_cnt / total_non_null) * 100, 2)
        })
        
    return {
        "total_records": int(len(series)),
        "unique_categories": int(series.nunique(dropna=True)),
        "null_count": int(series.isna().sum()),
        "distribution": categories
    }

def calculate_bivariate(df: pd.DataFrame, col_x: str, col_y: str) -> Dict[str, Any]:
    """Generates relationship analysis between two variables."""
    if col_x not in df.columns or col_y not in df.columns:
        raise ValueError(f"Columns {col_x} or {col_y} not found")
        
    sx = df[col_x]
    sy = df[col_y]
    
    x_is_num = pd.api.types.is_numeric_dtype(sx)
    y_is_num = pd.api.types.is_numeric_dtype(sy)
    
    # 1. Numeric vs Numeric
    if x_is_num and y_is_num:
        clean_pair = df[[col_x, col_y]].dropna()
        if len(clean_pair) < 2:
            return {"error": "Insufficient valid data pairs for correlation"}
            
        r_val, p_val = stats.pearsonr(clean_pair[col_x], clean_pair[col_y])
        rho_val, rho_p = stats.spearmanr(clean_pair[col_x], clean_pair[col_y])
        
        # Regression trendline
        slope, intercept, _, _, _ = stats.linregress(clean_pair[col_x], clean_pair[col_y])
        
        # Downsample scatter points for performance if dataset is large
        scatter_sample = clean_pair if len(clean_pair) <= 1200 else clean_pair.sample(1200, random_state=42)
        scatter_data = [
            {"x": round(float(row[col_x]), 3), "y": round(float(row[col_y]), 3)}
            for _, row in scatter_sample.iterrows()
        ]
        
        x_min = float(clean_pair[col_x].min())
        x_max = float(clean_pair[col_x].max())
        trendline = [
            {"x": round(x_min, 3), "y": round(float(slope * x_min + intercept), 3)},
            {"x": round(x_max, 3), "y": round(float(slope * x_max + intercept), 3)}
        ]
        
        return {
            "type": "numeric_vs_numeric",
            "pearson": {"r": round(float(r_val), 4), "p_value": float(p_val)},
            "spearman": {"rho": round(float(rho_val), 4), "p_value": float(rho_p)},
            "regression": {"slope": round(float(slope), 4), "intercept": round(float(intercept), 4), "r_squared": round(float(r_val**2), 4)},
            "scatter": scatter_data,
            "trendline": trendline
        }
        
    # 2. Numeric vs Categorical
    elif (x_is_num and not y_is_num) or (not x_is_num and y_is_num):
        num_col = col_x if x_is_num else col_y
        cat_col = col_y if x_is_num else col_x
        
        clean_df = df[[num_col, cat_col]].dropna()
        top_cats = clean_df[cat_col].value_counts().head(8).index.tolist()
        clean_df = clean_df[clean_df[cat_col].isin(top_cats)]
        
        group_stats = []
        groups_for_anova = []
        
        for cat in top_cats:
            group_vals = clean_df[clean_df[cat_col] == cat][num_col].astype(float)
            if len(group_vals) > 0:
                groups_for_anova.append(group_vals.values)
                q25 = float(group_vals.quantile(0.25))
                q75 = float(group_vals.quantile(0.75))
                group_stats.append({
                    "category": str(cat),
                    "count": int(len(group_vals)),
                    "mean": round(float(group_vals.mean()), 3),
                    "median": round(float(group_vals.median()), 3),
                    "std": round(float(group_vals.std()), 3) if len(group_vals) > 1 else 0.0,
                    "min": round(float(group_vals.min()), 3),
                    "max": round(float(group_vals.max()), 3),
                    "q25": round(q25, 3),
                    "q75": round(q75, 3)
                })
                
        anova_res = {}
        if len(groups_for_anova) >= 2:
            try:
                f_stat, f_p = stats.f_oneway(*groups_for_anova)
                anova_res = {"f_stat": round(float(f_stat), 3), "p_value": float(f_p)}
            except Exception:
                pass
                
        return {
            "type": "numeric_vs_categorical",
            "numerical_column": num_col,
            "categorical_column": cat_col,
            "groups": group_stats,
            "anova": anova_res
        }
        
    # 3. Categorical vs Categorical
    else:
        clean_df = df[[col_x, col_y]].dropna()
        top_x = clean_df[col_x].value_counts().head(6).index.tolist()
        top_y = clean_df[col_y].value_counts().head(6).index.tolist()
        clean_df = clean_df[clean_df[col_x].isin(top_x) & clean_df[col_y].isin(top_y)]
        
        crosstab = pd.crosstab(clean_df[col_x], clean_df[col_y])
        crosstab_dict = crosstab.to_dict()
        
        chi2, p, dof, _ = stats.chi2_contingency(crosstab)
        n = crosstab.sum().sum()
        cramers_v = np.sqrt(chi2 / (n * (min(crosstab.shape) - 1))) if n > 0 and min(crosstab.shape) > 1 else 0.0
        
        # Prepare stacked bar representation
        chart_data = []
        for x_val in crosstab.index:
            row_entry = {"category": str(x_val)}
            for y_val in crosstab.columns:
                row_entry[str(y_val)] = int(crosstab.loc[x_val, y_val])
            chart_data.append(row_entry)
            
        return {
            "type": "categorical_vs_categorical",
            "crosstab": {str(k): {str(sub_k): int(sub_v) for sub_k, sub_v in v.items()} for k, v in crosstab_dict.items()},
            "stacked_chart_data": chart_data,
            "y_categories": [str(c) for c in crosstab.columns],
            "chi2_test": {
                "chi2": round(float(chi2), 3),
                "p_value": float(p),
                "dof": int(dof),
                "cramers_v": round(float(cramers_v), 3)
            }
        }

def calculate_correlation_matrix(df: pd.DataFrame, method: str = "pearson") -> Dict[str, Any]:
    """Calculates correlation matrix across all numeric features with significance masking."""
    num_df = df.select_dtypes(include=[np.number]).dropna(how="all", axis=1)
    if num_df.empty or len(num_df.columns) < 2:
        return {"columns": [], "matrix": []}
        
    corr_matrix = num_df.corr(method=method).round(3)
    cols = list(corr_matrix.columns)
    
    # Also calculate pairwise p-values
    p_matrix = []
    matrix_rows = []
    for c1 in cols:
        row_vals = []
        p_vals = []
        for c2 in cols:
            val = float(corr_matrix.loc[c1, c2])
            row_vals.append(val if not np.isnan(val) else 0.0)
            
            clean_sub = num_df[[c1, c2]].dropna()
            if len(clean_sub) > 2 and c1 != c2:
                try:
                    _, p = stats.pearsonr(clean_sub[c1], clean_sub[c2])
                    p_vals.append(float(round(p, 4)))
                except Exception:
                    p_vals.append(1.0)
            else:
                p_vals.append(0.0 if c1 == c2 else 1.0)
                
        matrix_rows.append({"column": c1, "values": row_vals})
        p_matrix.append(p_vals)
        
    return {
        "method": method,
        "columns": cols,
        "matrix": matrix_rows,
        "p_values": p_matrix
    }

def calculate_multivariate_pca(df: pd.DataFrame, n_components: int = 2) -> Dict[str, Any]:
    """Generates PCA projection for 2D visualization of high-dimensional datasets."""
    num_df = df.select_dtypes(include=[np.number]).dropna()
    if len(num_df.columns) < 2 or len(num_df) < 5:
        return {"error": "Insufficient numerical columns for PCA"}
        
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(num_df)
    
    pca = PCA(n_components=min(n_components, len(num_df.columns)))
    coords = pca.fit_transform(scaled_data)
    
    sample_size = min(800, len(coords))
    sample_indices = np.random.choice(len(coords), size=sample_size, replace=False)
    
    points = [
        {"pc1": round(float(coords[i, 0]), 3), "pc2": round(float(coords[i, 1]), 3)}
        for i in sample_indices
    ]
    
    return {
        "variance_explained": [round(float(v), 4) for v in pca.explained_variance_ratio_],
        "total_variance_explained": round(float(np.sum(pca.explained_variance_ratio_)), 4),
        "loadings": {
            col: [round(float(pca.components_[c, idx]), 3) for c in range(pca.n_components_)]
            for idx, col in enumerate(num_df.columns)
        },
        "points": points
    }
