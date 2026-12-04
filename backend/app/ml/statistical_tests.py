"""
Statistical significance testing between machine learning models for HyperBench AI.
Performs paired Student's t-test and Wilcoxon signed-rank test over identical CV fold test scores.
"""
from typing import List, Dict, Any, Tuple
import numpy as np
from scipy import stats

def compute_pairwise_significance(
    model_scores: Dict[str, List[float]], display_names: Dict[str, str], alpha: float = 0.05
) -> List[Dict[str, Any]]:
    """
    Computes paired t-test and Wilcoxon signed-rank test across models with identical CV splits.
    model_scores: { 'model_key': [score_fold_1, score_fold_2, score_fold_3, score_fold_4, score_fold_5] }
    """
    results = []
    model_keys = list(model_scores.keys())

    for i in range(len(model_keys)):
        for j in range(i + 1, len(model_keys)):
            m_a = model_keys[i]
            m_b = model_keys[j]
            scores_a = np.array(model_scores[m_a])
            scores_b = np.array(model_scores[m_b])

            # Ensure equal lengths
            min_len = min(len(scores_a), len(scores_b))
            scores_a = scores_a[:min_len]
            scores_b = scores_b[:min_len]

            # 1. Paired Student's t-test
            t_stat = None
            t_p_val = None
            try:
                ttest_res = stats.ttest_rel(scores_a, scores_b)
                t_stat = round(float(ttest_res.statistic), 4) if not np.isnan(ttest_res.statistic) else 0.0
                t_p_val = round(float(ttest_res.pvalue), 4) if not np.isnan(ttest_res.pvalue) else 1.0
            except Exception:
                t_stat = 0.0
                t_p_val = 1.0

            # 2. Wilcoxon signed-rank test
            w_stat = None
            w_p_val = None
            try:
                # Handle zero differences
                diffs = scores_a - scores_b
                if np.all(diffs == 0):
                    w_stat = 0.0
                    w_p_val = 1.0
                else:
                    wilc_res = stats.wilcoxon(scores_a, scores_b, zero_method="wilcox")
                    w_stat = round(float(wilc_res.statistic), 4) if not np.isnan(wilc_res.statistic) else 0.0
                    w_p_val = round(float(wilc_res.pvalue), 4) if not np.isnan(wilc_res.pvalue) else 1.0
            except Exception:
                w_stat = 0.0
                w_p_val = 1.0

            is_sig = (t_p_val is not None and t_p_val < alpha) or (w_p_val is not None and w_p_val < alpha)

            name_a = display_names.get(m_a, m_a)
            name_b = display_names.get(m_b, m_b)
            mean_a = np.mean(scores_a)
            mean_b = np.mean(scores_b)

            if is_sig:
                winner = name_a if mean_a > mean_b else name_b
                loser = name_b if mean_a > mean_b else name_a
                summary = f"{winner} significantly outperforms {loser} (p={t_p_val:.3f}, α=0.05)."
            else:
                summary = f"No statistically significant difference between {name_a} and {name_b} (p={t_p_val:.3f})."

            results.append({
                "model_a": m_a,
                "model_b": m_b,
                "model_a_display": name_a,
                "model_b_display": name_b,
                "mean_a": round(float(mean_a), 4),
                "mean_b": round(float(mean_b), 4),
                "t_stat": t_stat,
                "t_p_value": t_p_val,
                "wilcoxon_stat": w_stat,
                "wilcoxon_p_value": w_p_val,
                "is_significant": is_sig,
                "summary": summary
            })

    return results
