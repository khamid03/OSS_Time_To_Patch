"""
evaluate.py - Survival analysis evaluation metrics.

METRICS
1. C-index (Concordance Index)
   Range: 0.5 (random) to 1.0 (perfect).
   For every comparable pair of subjects, measures how often the model
   correctly ranks who has the shorter TTP.  Analogous to AUC for binary
   classification.  Threshold: >0.7 good, >0.8 strong.

2. IBS (Integrated Brier Score)
   Range: 0 (perfect) to 0.25 (random uninformative model).
   Average squared error between predicted survival probability S(t) and
   the true binary outcome I(T > t) across a grid of time points.

   NOTE: Standard sksurv IBS uses IPCW weights that require a non-degenerate
   censoring distribution.  All rows in this dataset are observed events (no
   censoring), so the IPCW estimator is ill-conditioned.  We instead use a
   direct (no-IPCW) Brier score, which is the correct and valid estimator
   when there is no censoring.  This must be stated clearly in the thesis.

   IBS is computed two ways depending on what the model exposes:
     a) surv_fn path  -- RSF / EST / DeepHit: call surv_fn(X_test) to get
        per-subject S(t) step functions, then evaluate on a time grid.
     b) Breslow path  -- CoxPH / XGBoost-Cox / DeepSurv: estimate the
        baseline hazard H0(t) from training data via the Breslow estimator,
        then construct S_i(t) = exp(-H0(t) * exp(risk_i)).

3. Time-AUC (Uno cumulative/dynamic AUC)
   Discriminative ability at specific time horizons.
"""

import logging
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from config import OUTPUT_DIR
from features import sksurv_targets

logger = logging.getLogger(__name__)


#C-index

def concordance_index(T_test: np.ndarray, E_test: np.ndarray,
                      risk: np.ndarray) -> float:
    """Harrell C-index.  Higher risk score => shorter predicted TTP."""
    from sksurv.metrics import concordance_index_censored
    y       = sksurv_targets(T_test, E_test)
    c, *_   = concordance_index_censored(y["event"], y["time"], risk)
    return float(c)


#Brier score (no censoring)

def brier_score_no_censoring(
    T_test: np.ndarray,
    surv_matrix: np.ndarray,   # shape (n_test, n_times)
    times: np.ndarray,
) -> tuple:
    """
    BS(t) = mean_i [ (I(T_i <= t) - (1 - S_hat_i(t)))^2 ]

    Valid ONLY when all observations are events (no censoring).
    Integrates via trapezoid rule and normalises by the time range.
    Returns (IBS scalar, per-time BS array).
    """
    scores = []
    for j, t in enumerate(times):
        observed        = (T_test <= t).astype(float)
        predicted_event = 1.0 - surv_matrix[:, j]
        scores.append(float(np.mean((observed - predicted_event) ** 2)))
    scores = np.array(scores)
    span   = times[-1] - times[0]
    if span < 1e-12:
        return float("nan"), scores
    ibs = float(np.trapezoid(scores, times) / span)
    return ibs, scores


#IBS via survival function (RSF / EST / DeepHit)

def compute_ibs(
    T_train: np.ndarray, E_train: np.ndarray,
    T_test: np.ndarray,
    surv_fn: Callable,
    X_test: np.ndarray,
) -> float:
    """
    Build a (n_test, n_times) survival matrix by calling surv_fn(X_test),
    then compute the no-IPCW IBS.

    Time grid: percentiles of test durations capped at the 95th percentile
    of training durations to avoid extrapolation.
    """
    try:
        times = np.unique(np.percentile(T_test,
                                        [10, 20, 30, 40, 50, 60, 70, 80, 90]))
        t_cap = float(np.percentile(T_train, 95))
        times = times[times <= t_cap]
        if len(times) < 2:
            return float("nan")

        fns         = surv_fn(X_test)
        surv_matrix = np.vstack([fn(times) for fn in fns])   # (n, n_times)
        ibs, _      = brier_score_no_censoring(T_test, surv_matrix, times)
        return round(ibs, 4) if np.isfinite(ibs) else float("nan")
    except Exception as exc:
        logger.warning("IBS failed: %s", exc)
        return float("nan")


#IBS via Breslow estimator (CoxPH / XGBoost-Cox / DeepSurv)

def _breslow_baseline_hazard(
    T_train: np.ndarray, E_train: np.ndarray, risk_train: np.ndarray,
) -> tuple:
    """
    Breslow estimator of the cumulative baseline hazard H_0(t).

        H_0(t) = sum_{t_i <= t, event=1}  1 / sum_{j: T_j >= t_i} exp(risk_j)

    Centred at the MEAN risk (not max).  Max-centering is numerically stable
    but causes catastrophic underflow when risk scores have large variance
    (e.g. XGBoost-Cox): all exp(r_j - max) except the top subject collapse to
    ~0, the risk-set degenerates to 1, H0 grows ~= n_events, and every test
    survival collapses to 0.  Mean-centering keeps exp() values balanced
    around 1 and avoids this.  Clipping at ±500 prevents any remaining
    overflow (exp(500) ≈ 5e217 >> float64 max ≈ 1.8e308 is still safe;
    exp(710) overflows).

    Returns (sorted_event_times, H0_at_those_times, center_used).
    """
    center = float(np.mean(risk_train))
    r      = np.clip(risk_train - center, -500, 500)
    exp_r  = np.exp(r)

    order     = np.argsort(T_train)
    T_s, E_s  = T_train[order], E_train[order].astype(bool)
    exp_s     = exp_r[order]

    # reverse cumsum => risk set size at each time point
    risk_set   = np.cumsum(exp_s[::-1])[::-1]
    increments = np.where(E_s, 1.0 / np.maximum(risk_set, 1e-12), 0.0)
    H0         = np.cumsum(increments)

    mask = E_s
    return T_s[mask], H0[mask], center


def compute_ibs_breslow(
    T_train: np.ndarray, E_train: np.ndarray, risk_train: np.ndarray,
    T_test: np.ndarray,  risk_test: np.ndarray,
) -> float:
    """
    IBS for Cox-style models (linear predictor risk score).
    Constructs S_i(t) = exp(-H_0(t) * exp(risk_i)) using the Breslow
    baseline hazard estimated from training data.
    """
    try:
        times = np.unique(np.percentile(T_test,
                                        [10, 20, 30, 40, 50, 60, 70, 80, 90]))
        t_cap = float(np.percentile(T_train, 95))
        times = times[times <= t_cap]
        if len(times) < 2:
            return float("nan")

        ev_times, H0, center = _breslow_baseline_hazard(
            T_train, E_train, risk_train)
        if len(ev_times) == 0:
            return float("nan")

        # Evaluate H0 step function on the time grid
        idx     = np.searchsorted(ev_times, times, side="right") - 1
        H0_grid = np.where(idx >= 0,
                           H0[np.clip(idx, 0, len(H0) - 1)], 0.0)

        # Construct survival matrix; use the same centre as the Breslow computation
        r_test      = np.clip(risk_test - center, -500, 500)
        exp_r_test  = np.exp(r_test)[:, None]                    # (n_test, 1)
        surv_matrix = np.exp(-H0_grid[None, :] * exp_r_test)    # (n_test, n_t)

        # Sanity check: if the matrix is degenerate (all near 0 or all near 1)
        # the Breslow path cannot produce a meaningful IBS — return NaN.
        med_surv = float(np.median(surv_matrix))
        if med_surv < 0.01 or med_surv > 0.99:
            logger.warning("Breslow survival matrix is degenerate "
                           "(median S=%.4f) — IBS set to NaN", med_surv)
            return float("nan")

        ibs, _ = brier_score_no_censoring(T_test, surv_matrix, times)
        return round(ibs, 4) if np.isfinite(ibs) else float("nan")
    except Exception as exc:
        logger.warning("IBS (Breslow) failed: %s", exc)
        return float("nan")


#Time-AUC

def compute_time_auc(
    T_train: np.ndarray, E_train: np.ndarray,
    T_test: np.ndarray,  E_test: np.ndarray,
    risk: np.ndarray,
) -> Dict[str, float]:
    """
    Uno cumulative/dynamic AUC at [25th, 50th, 75th, 90th] percentile times.

    Time horizons are anchored on training events and capped below the
    smaller of max(T_train_events) and max(T_test_events) * 0.99 to stay
    within the IPCW support of both distributions.
    """
    from sksurv.metrics import cumulative_dynamic_auc
    y_train = sksurv_targets(T_train, E_train)
    y_test  = sksurv_targets(T_test,  E_test)

    times = np.percentile(T_train[E_train.astype(bool)], [25, 50, 75, 90])
    t_max = min(float(T_train[E_train.astype(bool)].max()),
                float(T_test[E_test.astype(bool)].max())) * 0.99
    times = np.unique(times[times < t_max])
    if len(times) == 0:
        return {}
    try:
        auc, mean_auc = cumulative_dynamic_auc(y_train, y_test, risk, times)
        result = {f"AUC@{t:.0f}d": round(float(a), 4)
                  for t, a in zip(times, auc)}
        result["mean_AUC"] = round(float(mean_auc), 4)
        return result
    except Exception as exc:
        logger.warning("Time-AUC failed: %s", exc)
        return {}


#Master evaluate function

def evaluate_model(
    name: str,
    risk: np.ndarray,
    T_train: np.ndarray, E_train: np.ndarray,
    T_test: np.ndarray,  E_test: np.ndarray,
    surv_fn: Optional[Callable] = None,
    X_test:  Optional[np.ndarray] = None,
    risk_train: Optional[np.ndarray] = None,
    train_time: float = 0.0,
) -> Dict[str, Any]:
    """
    Compute all metrics for one model.

    IBS resolution order:
      1. surv_fn + X_test provided  => call surv_fn(X_test) directly
         (RSF, ExtraSurvivalTrees, DeepHit)
      2. risk_train provided        => Breslow baseline hazard
         (CoxPH, XGBoost-Cox, DeepSurv)
      3. Neither                    => IBS = NaN
    """
    results: Dict[str, Any] = {
        "model":         name,
        "train_time_s":  round(train_time, 2),
    }

    try:
        results["C-index"] = round(
            concordance_index(T_test, E_test, risk), 4)
    except Exception as exc:
        logger.warning("%s C-index failed: %s", name, exc)
        results["C-index"] = float("nan")

    if surv_fn is not None and X_test is not None:
        results["IBS"] = compute_ibs(T_train, E_train, T_test, surv_fn, X_test)
    elif risk_train is not None:
        results["IBS"] = compute_ibs_breslow(
            T_train, E_train, risk_train, T_test, risk)
    else:
        results["IBS"] = float("nan")

    auc_dict = compute_time_auc(T_train, E_train, T_test, E_test, risk)
    results.update(auc_dict)

    logger.info("%-35s  C-index=%.4f  IBS=%.4f  train=%.1fs",
                name, results["C-index"],
                results.get("IBS", float("nan")), train_time)
    return results


def save_metrics_table(all_results: List[Dict], path=None) -> pd.DataFrame:
    df   = pd.DataFrame(all_results).sort_values("C-index", ascending=False)
    path = path or OUTPUT_DIR / "metrics_table.csv"
    df.to_csv(path, index=False)
    logger.info("Metrics table -> %s", path)
    print("\n" + "=" * 70)
    print("MODEL COMPARISON")
    print("=" * 70)
    print(df.to_string(index=False))
    return df
