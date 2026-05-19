"""
visualize.py - Publication-quality survival analysis plots.

All figures saved to FIGURE_DIR as PNG (300 dpi) and PDF.
FIGURE_DIR is patched at runtime in reactive-only mode so outputs go to
figures/reactive_only/ without touching this file.
"""

import logging
from typing import List, Optional

import matplotlib
matplotlib.use("Agg")   # non-interactive; safe for server / headless runs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config import FIGURE_DIR

logger  = logging.getLogger(__name__)
PALETTE = sns.color_palette("colorblind", 8)

plt.rcParams.update({
    "figure.dpi":        150,
    "savefig.dpi":       300,
    "font.family":       "serif",
    "font.size":         11,
    "axes.titlesize":    13,
    "axes.labelsize":    11,
    "legend.fontsize":   9,
    "axes.spines.top":   False,
    "axes.spines.right": False,
})


def _save(fig: plt.Figure, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(FIGURE_DIR / f"{name}.{ext}", bbox_inches="tight")
    logger.info("Saved figure -> %s/(png|pdf)", FIGURE_DIR / name)
    plt.close(fig)


# TTP distribution

def plot_ttp_distribution(df: pd.DataFrame,
                          duration_col: str = "ttp_days") -> None:
    """Log-scale histogram of |TTP|, split by pre_patched flag.
    Gracefully skips empty groups (e.g. in reactive-only mode)."""
    groups = [
        (0, "Reactive (fix after disclosure)",   PALETTE[1]),
        (1, "Pre-patched (fix before disclosure)", PALETTE[0]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, log in zip(axes, [False, True]):
        any_plotted = False
        for flag, label, color in groups:
            sub = df[df["pre_patched"] == flag][duration_col]
            if len(sub) == 0:
                continue
            ax.hist(sub, bins=60, alpha=0.65, label=label, color=color,
                    edgecolor="white", linewidth=0.3)
            any_plotted = True
        ax.set_xlabel("|TTP| (days)")
        ax.set_ylabel("Count")
        if log:
            ax.set_xscale("log")
            ax.set_title("|TTP| Distribution (log scale)")
        else:
            ax.set_title("|TTP| Distribution (linear scale)")
        if any_plotted:
            ax.legend()
    fig.suptitle("Time-to-Patch Distribution by Patch Regime", fontweight="bold")
    fig.tight_layout()
    _save(fig, "01_ttp_distribution")


# TTP by CVSS feature

def plot_ttp_by_feature(df: pd.DataFrame,
                        duration_col: str = "ttp_days") -> None:
    """Box plots of |TTP| by key CVSS features (log scale, no outliers)."""
    features = [
        ("attack_vector",        "Attack Vector"),
        ("attack_complexity",    "Attack Complexity"),
        ("privileges_required",  "Privileges Required"),
        ("user_interaction",     "User Interaction"),
        ("confidentiality_scope_sc", "Scope"),
    ]
    fig, axes = plt.subplots(1, len(features), figsize=(18, 5), sharey=False)
    for ax, (col, title) in zip(axes, features):
        if col not in df.columns or df[col].nunique() < 2:
            ax.set_visible(False)
            continue
        order = (df.groupby(col)[duration_col]
                   .median().sort_values().index.tolist())
        sns.boxplot(data=df, x=col, y=duration_col, order=order, ax=ax,
                    palette="colorblind", showfliers=False, width=0.5)
        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xlabel("")
        ax.set_ylabel("|TTP| days (log)" if ax is axes[0] else "")
        ax.tick_params(axis="x", rotation=20)
    fig.suptitle("|TTP| by CVSS Metric (median, IQR, no outliers)",
                 fontweight="bold")
    fig.tight_layout()
    _save(fig, "02_ttp_by_cvss_features")


# Kaplan-Meier curves

def plot_kaplan_meier(
    df: pd.DataFrame,
    duration_col: str = "ttp_days",
    event_col:    str = "event",
    group_col:    str = "attack_vector",
    title:        str = "Kaplan-Meier by Attack Vector",
    fname:        str = "03_km_attack_vector",
) -> None:
    """KM survival curves stratified by a categorical feature, with log-rank p."""
    from lifelines import KaplanMeierFitter
    from lifelines.statistics import multivariate_logrank_test

    groups = df[group_col].dropna().unique()
    if len(groups) < 2:
        logger.warning("plot_kaplan_meier: %s has <2 groups -- skipping", group_col)
        return

    fig, ax = plt.subplots(figsize=(9, 5))
    for i, grp in enumerate(groups):
        sub = df[df[group_col] == grp]
        kmf = KaplanMeierFitter()
        kmf.fit(sub[duration_col], sub[event_col],
                label=f"{grp} (n={len(sub)})")
        kmf.plot_survival_function(ax=ax, ci_show=True,
                                   color=PALETTE[i % len(PALETTE)])
    try:
        res = multivariate_logrank_test(
            df[duration_col], df[group_col], df[event_col])
        ax.set_title(f"{title}\nLog-rank p = {res.p_value:.4f}",
                     fontweight="bold")
    except Exception:
        ax.set_title(title, fontweight="bold")

    ax.set_xlabel("|TTP| (days)")
    ax.set_ylabel("Survival probability S(t)")
    ax.set_xscale("log")
    ax.legend(loc="lower left")
    fig.tight_layout()
    _save(fig, fname)


def plot_km_pre_patched(df: pd.DataFrame,
                        duration_col: str = "ttp_days",
                        event_col:    str = "event") -> None:
    """KM comparing pre-patched vs reactive rows (skipped in reactive-only mode)."""
    plot_kaplan_meier(
        df, duration_col, event_col,
        group_col="pre_patched",
        title="Kaplan-Meier: Pre-patched vs Reactive",
        fname="04_km_pre_patched",
    )


# Model comparison

def plot_model_comparison(metrics_df: pd.DataFrame) -> None:
    """Horizontal bar chart of C-index for all models."""
    df  = metrics_df.dropna(subset=["C-index"]).sort_values("C-index")
    fig, ax = plt.subplots(figsize=(9, max(4, len(df) * 0.7)))
    bars = ax.barh(df["model"], df["C-index"],
                   color=PALETTE[:len(df)], edgecolor="white")
    ax.axvline(0.5, color="red", linestyle="--", linewidth=1,
               label="Random baseline (0.5)")
    ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=9)
    ax.set_xlabel("Concordance Index (C-index)")
    ax.set_title("Model Comparison -- C-index on Test Set", fontweight="bold")
    lo = max(0.3, df["C-index"].min() - 0.05)
    hi = min(1.0, df["C-index"].max() + 0.05)
    ax.set_xlim(lo, hi)
    ax.legend()
    fig.tight_layout()
    _save(fig, "05_model_comparison_cindex")


def plot_training_times(metrics_df: pd.DataFrame) -> None:
    """Bar chart of training time per model."""
    if "train_time_s" not in metrics_df.columns:
        return
    df  = metrics_df.sort_values("train_time_s", ascending=False)
    fig, ax = plt.subplots(figsize=(9, max(4, len(df) * 0.7)))
    bars = ax.barh(df["model"], df["train_time_s"],
                   color=PALETTE[:len(df)], edgecolor="white")
    ax.bar_label(bars, fmt="%.1fs", padding=3, fontsize=9)
    ax.set_xlabel("Training Time (seconds)")
    ax.set_title("Model Training Time Comparison", fontweight="bold")
    fig.tight_layout()
    _save(fig, "06_training_times")


#Feature importance

def plot_feature_importance(
    importances:   np.ndarray,
    feature_names: list,
    model_name:    str,
    top_n:         int = 25,
    fname:         str = "07_feature_importance",
) -> None:
    """Horizontal bar chart of top-N feature importances."""
    top_n  = min(top_n, len(importances))
    idx    = np.argsort(importances)[-top_n:]
    names  = [feature_names[i] for i in idx]
    values = importances[idx]

    fig, ax = plt.subplots(figsize=(9, max(5, top_n * 0.35)))
    ax.barh(names, values, color=PALETTE[2], edgecolor="white")
    ax.set_xlabel("Feature Importance")
    ax.set_title(f"Top {top_n} Feature Importances -- {model_name}",
                 fontweight="bold")
    fig.tight_layout()
    _save(fig, fname)


# SHAP summary

def plot_shap_summary(
    model,
    X_sample:      np.ndarray,
    feature_names: list,
    model_name:    str,
    max_display:   int = 20,
    fname:         str = "09_shap_summary",
) -> None:
    """
    SHAP beeswarm plot.  Tries TreeExplainer first (fast, exact for trees);
    falls back to KernelExplainer (model-agnostic, slower) for models not
    supported by TreeExplainer such as sksurv RandomSurvivalForest.
    """
    try:
        import shap
        shap_vals = None

        # Fast path: tree-native explainer
        try:
            explainer = shap.TreeExplainer(model)
            shap_vals = explainer.shap_values(X_sample)
        except Exception:
            pass   # fall through to KernelExplainer

        #Slow path: model-agnostic KernelExplainer 
        if shap_vals is None:
            # Build a small background set (k-means summarises the data)
            n_bg  = min(50, len(X_sample))
            bg    = shap.kmeans(X_sample, min(10, n_bg))

            def _predict(X):
                try:
                    return model.predict(X)
                except Exception:
                    return model.predict_risk(X)

            explainer = shap.KernelExplainer(_predict, bg)
            # Limit to 50 samples so the O(n·nsamples) cost stays reasonable
            X_eval    = X_sample[:min(50, len(X_sample))]
            shap_vals = explainer.shap_values(X_eval, nsamples=100, silent=True)
            X_sample  = X_eval   # align for summary_plot

        shap.summary_plot(shap_vals, X_sample, feature_names=feature_names,
                          max_display=max_display, show=False)
        plt.title(f"SHAP Feature Contributions -- {model_name}",
                  fontweight="bold")
        _save(plt.gcf(), fname)
    except Exception as exc:
        logger.warning("SHAP plot failed for %s: %s", model_name, exc)


#Survival function curves

def plot_survival_curves(
    surv_fns:  list,
    labels:    list,
    title:     str = "Predicted Survival Functions",
    fname:     str = "10_survival_curves",
    time_grid: Optional[np.ndarray] = None,
) -> None:
    """
    Overlay predicted S(t) curves for a handful of example subjects.

    Accepts both sksurv StepFunction objects (have a .x attribute) and
    plain callables (e.g. DeepHit lambda wrappers).  If neither a time_grid
    nor a .x attribute is available, falls back to a log-spaced grid.
    """
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, (fn, label) in enumerate(zip(surv_fns, labels)):
        try:
            # Resolve time axis: explicit grid > sksurv step fn knots > fallback
            if time_grid is not None:
                t = time_grid
            elif hasattr(fn, "x"):
                t = fn.x
            else:
                t = np.logspace(0, 4, 200)   # 1 to 10 000 days, log-spaced
            s = fn(t)
            ax.step(t, s, where="post",
                    color=PALETTE[i % len(PALETTE)], label=label)
        except Exception as exc:
            logger.warning("Survival curve %s failed: %s", label, exc)

    ax.set_xlabel("Time (days)")
    ax.set_ylabel("S(t)")
    ax.set_title(title, fontweight="bold")
    ax.set_xscale("log")
    ax.legend(fontsize=8)
    fig.tight_layout()
    _save(fig, fname)


#Year trend

def plot_ttp_trend_by_year(df: pd.DataFrame,
                           duration_col: str = "ttp_days") -> None:
    """Median |TTP| per CVE year to show whether patch speed is changing."""
    agg = (df.groupby("cve_year")[duration_col]
             .agg(["median", "count"])
             .reset_index())
    if len(agg) < 2:
        return

    fig, ax1 = plt.subplots(figsize=(10, 4))
    ax2 = ax1.twinx()
    ax1.plot(agg["cve_year"], agg["median"], marker="o",
             color=PALETTE[0], linewidth=2, label="Median |TTP|")
    ax2.bar(agg["cve_year"], agg["count"], alpha=0.25,
            color=PALETTE[2], label="CVE count")
    ax1.set_xlabel("CVE Year")
    ax1.set_ylabel("Median |TTP| (days)")
    ax2.set_ylabel("Number of CVEs")
    ax1.set_title("Median |TTP| and CVE Count by Year", fontweight="bold")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left")
    fig.tight_layout()
    _save(fig, "11_ttp_trend_by_year")
