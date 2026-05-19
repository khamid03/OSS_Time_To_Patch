"""
main.py - OSS TTP Survival Analysis Pipeline.
Run
---
    python main.py                          # full pipeline (all 9015 instances)
    python main.py --no-embeddings          # skip embedding generation
    python main.py --quick                  # CoxPH + RSF only (fast dev loop)
    python main.py --reactive-only          # only reactive instances (pre_patched==0)
    python main.py --reactive-only --quick  # reactive-only, fast models
Reactive-only mode
------------------
Filters to the ~279 rows where fix_datetime > discovery_datetime (the patch
came AFTER public CVE disclosure).  This lets you compare model behaviour on
two fundamentally different regimes.

Key differences applied automatically:
  - Outputs go to outputs/reactive_only/ and figures/reactive_only/ (no overwrites)
  - pre_patched dropped from features (constant = 0 in this subset)
  - EMBEDDING_PCA_DIM reduced from 64 to 20 (keeps p/n ratio sensible)
  - TEST_YEAR shifted from 2025 to 2024 (44 test rows vs 20 -- more reliable metrics)
  - All model hyperparameters tuned for ~200 training rows (smaller nets,
    shallower trees, stronger regularisation)
"""

import argparse
import logging
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

import config
import features  as feat_mod
import evaluate  as eval_mod
import visualize as viz_mod

from config import DATA_PATH, RANDOM_SEED
from preprocess import load_and_clean
from features   import build_feature_matrix, get_feature_names, temporal_split
from evaluate   import evaluate_model, save_metrics_table
from visualize  import (
    plot_ttp_distribution, plot_ttp_by_feature, plot_km_pre_patched,
    plot_kaplan_meier, plot_ttp_trend_by_year,
    plot_model_comparison, plot_training_times,
    plot_feature_importance, plot_shap_summary,
    plot_survival_curves,
)

logger = logging.getLogger(__name__)
np.random.seed(RANDOM_SEED)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--no-embeddings",  action="store_true")
    p.add_argument("--force-embeddings", action="store_true")
    p.add_argument("--quick",          action="store_true",
                   help="CoxPH + RSF only -- fast dev loop")
    p.add_argument("--reactive-only",  action="store_true",
                   help="Use only reactive instances (pre_patched==0)")
    p.add_argument("--data",           default=str(DATA_PATH))
    return p.parse_args()


def _patch_dirs_for_reactive():
    """
    Redirect all output paths and swap in reactive-tuned hyperparameters.

    Python resolves module-level globals at call time, not import time, so
    patching a module attribute (e.g. mdl_mod.RSF_PARAMS) before any class
    is instantiated makes every subsequent __init__ use the new value.
    """
    import models as mdl_mod
    from config import (
        REACTIVE_COXPH_PENALIZER,  REACTIVE_DEEPHIT_CFG,
        REACTIVE_DEEPSURV_CFG,     REACTIVE_EMBEDDING_PCA_DIM,
        REACTIVE_EST_PARAMS,       REACTIVE_RSF_PARAMS,
        REACTIVE_TEST_YEAR,        REACTIVE_XGB_PARAMS,
    )

    subdir  = "reactive_only"
    new_out = config.OUTPUT_DIR.parent / "outputs" / subdir
    new_fig = config.FIGURE_DIR.parent / "figures"  / subdir
    new_mdl = config.MODEL_DIR.parent  / "models"   / subdir
    for d in (new_out, new_fig, new_mdl):
        d.mkdir(parents=True, exist_ok=True)

    #Config (source of truth)
    config.OUTPUT_DIR     = new_out
    config.FIGURE_DIR     = new_fig
    config.MODEL_DIR      = new_mdl
    config.NUMERICAL_COLS = [c for c in config.NUMERICAL_COLS
                              if c != "pre_patched"]

    #Visualize
    viz_mod.FIGURE_DIR          = new_fig

    #Evaluate
    eval_mod.OUTPUT_DIR         = new_out

    #Models
    mdl_mod.MODEL_DIR           = new_mdl
    mdl_mod.COXPH_PENALIZER     = REACTIVE_COXPH_PENALIZER
    mdl_mod.RSF_PARAMS          = REACTIVE_RSF_PARAMS
    mdl_mod.XGB_PARAMS          = REACTIVE_XGB_PARAMS
    mdl_mod.DEEPSURV_CFG        = REACTIVE_DEEPSURV_CFG
    mdl_mod.DEEPHIT_CFG         = REACTIVE_DEEPHIT_CFG
    mdl_mod.EST_PARAMS          = REACTIVE_EST_PARAMS

    #Features
    feat_mod.NUMERICAL_COLS     = config.NUMERICAL_COLS
    feat_mod.EMBEDDING_PCA_DIM  = REACTIVE_EMBEDDING_PCA_DIM
    feat_mod.TEST_YEAR          = REACTIVE_TEST_YEAR

    return new_out, new_fig


def main():
    args = parse_args()

    # Patch dirs and hyperparams BEFORE the log file is opened
    if args.reactive_only:
        new_out, new_fig = _patch_dirs_for_reactive()
        out_dir, fig_dir = new_out, new_fig
    else:
        out_dir = config.OUTPUT_DIR
        fig_dir = config.FIGURE_DIR

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(str(out_dir / "pipeline.log"), mode="w"),
        ],
    )

    logger.info("=" * 65)
    logger.info("OSS TTP SURVIVAL ANALYSIS PIPELINE")
    logger.info("MODE: %s",
                "REACTIVE-ONLY (pre_patched==0)" if args.reactive_only
                else "FULL DATASET (pre_patched + reactive)")
    logger.info("=" * 65)
    t_start = time.time()

    # 1. Preprocess
    logger.info("\n[1/5] PREPROCESSING")
    df = load_and_clean(args.data)

    if args.reactive_only:
        before = len(df)
        df = df[df["pre_patched"] == 0].copy().reset_index(drop=True)
        logger.info("Reactive filter: kept %d / %d rows "
                    "(fix came AFTER public disclosure)", len(df), before)

    # 2. Embeddings
    embeddings = None
    if not args.no_embeddings:
        logger.info("\n[2/5] EMBEDDINGS")
        try:
            from embeddings import generate_embeddings
            embeddings = generate_embeddings(df, force=args.force_embeddings)
        except Exception as exc:
            logger.warning("Embeddings failed (%s) -- using structured only.", exc)
    else:
        logger.info("\n[2/5] EMBEDDINGS -- skipped")

    # 3. Features & temporal split
    logger.info("\n[3/5] FEATURE ENGINEERING")
    X, T, E, prep, emb_dim_used = build_feature_matrix(df, embeddings)
    feat_names = get_feature_names(prep, emb_dim_used)
    splits     = temporal_split(df, X, T, E)

    X_tr, T_tr, E_tr = splits["X_train"], splits["T_train"], splits["E_train"]
    X_va, T_va, E_va = splits["X_val"],   splits["T_val"],   splits["E_val"]
    X_te, T_te, E_te = splits["X_test"],  splits["T_test"],  splits["E_test"]

    # 4. Exploratory plots
    logger.info("\n[4/5] VISUALISATION")
    eda_plots = [
        (plot_ttp_distribution,  dict(df=df)),
        (plot_ttp_by_feature,    dict(df=df)),
        (plot_ttp_trend_by_year, dict(df=df)),
    ]
    # plot_km_pre_patched compares the two regimes; meaningless when only
    # one regime (reactive) is present.
    if not args.reactive_only:
        eda_plots.insert(2, (plot_km_pre_patched, dict(df=df)))

    for fn, kw in eda_plots:
        try:
            fn(**kw)
        except Exception as e:
            logger.warning("%s failed: %s", fn.__name__, e)

    for col, fname in [
        ("attack_vector",     "03_km_attack_vector"),
        ("attack_complexity", "03b_km_complexity"),
        ("cwe_category",      "03c_km_cwe"),
    ]:
        try:
            plot_kaplan_meier(df, group_col=col, fname=fname,
                              title=f"KM -- {col.replace('_', ' ').title()}")
        except Exception as e:
            logger.warning("KM %s failed: %s", col, e)

    # 5. Models
    logger.info("\n[5/5] MODELS")
    results = []

    # CoxPH -- linear proportional-hazards baseline
    try:
        from models import CoxPHModel
        cox = CoxPHModel()
        cox.fit(X_tr, T_tr, E_tr, feat_names)
        risk = cox.predict_risk(X_te)
        res = evaluate_model(cox.name, risk, T_tr, E_tr, T_te, E_te,
                             surv_fn=cox.predict_survival_function,
                             X_test=X_te, train_time=cox.train_time)
        results.append(res)
        cox.save()
        if cox.feature_importances_ is not None:
            plot_feature_importance(cox.feature_importances_, feat_names,
                                    "CoxPH", fname="07a_coxph_importance")
    except Exception as e:
        logger.error("CoxPH failed: %s", e)

    # RSF -- non-parametric tree ensemble
    try:
        from models import RSFModel
        rsf = RSFModel()
        rsf.fit(X_tr, T_tr, E_tr, X_va, T_va, E_va)
        risk = rsf.predict_risk(X_te)
        res = evaluate_model(rsf.name, risk, T_tr, E_tr, T_te, E_te,
                             surv_fn=rsf.predict_survival_function,
                             X_test=X_te, train_time=rsf.train_time)
        results.append(res)
        rsf.save()
        if rsf.feature_importances_ is not None:
            plot_feature_importance(rsf.feature_importances_, feat_names,
                                    "RSF", fname="07b_rsf_importance")
            try:
                plot_shap_summary(rsf.model, X_te[:300], feat_names,
                                  "RSF", fname="09_rsf_shap")
            except Exception as e:
                logger.warning("SHAP failed: %s", e)
        try:
            n_curves = min(6, len(X_te))
            fns = rsf.predict_survival_function(X_te[:n_curves])
            plot_survival_curves(fns, [f"Subject {i}" for i in range(n_curves)],
                                 fname="10_rsf_survival_curves")
        except Exception as e:
            logger.warning("Survival curves failed: %s", e)
    except Exception as e:
        logger.error("RSF failed: %s", e)

    if not args.quick:
        # XGBoost-Cox -- gradient-boosted Cox proportional hazards
        try:
            from models import XGBCoxModel
            xgb = XGBCoxModel()
            xgb.fit(X_tr, T_tr, E_tr, X_va, T_va, E_va)
            risk    = xgb.predict_risk(X_te)
            risk_tr = xgb.predict_risk(X_tr)
            res = evaluate_model(xgb.name, risk, T_tr, E_tr, T_te, E_te,
                                 risk_train=risk_tr, train_time=xgb.train_time)
            results.append(res)
            xgb.save()
            plot_feature_importance(xgb.feature_importances_, feat_names,
                                    "XGBoost-Cox", fname="07c_xgb_importance")
        except Exception as e:
            logger.error("XGBoost-Cox failed: %s", e)

        # DeepSurv -- neural Cox model
        try:
            from models import DeepSurvModel
            ds = DeepSurvModel()
            ds.fit(X_tr, T_tr, E_tr, X_va, T_va, E_va)
            if ds.model is not None:
                risk    = ds.predict_risk(X_te)
                risk_tr = ds.predict_risk(X_tr)
                res = evaluate_model(ds.name, risk, T_tr, E_tr, T_te, E_te,
                                     risk_train=risk_tr,
                                     train_time=ds.train_time)
                results.append(res)
                ds.save()
        except Exception as e:
            logger.error("DeepSurv failed: %s", e)

        # ExtraSurvivalTrees -- extremely randomised survival trees
        try:
            from models import ExtraSurvivalTreesModel
            est = ExtraSurvivalTreesModel()
            est.fit(X_tr, T_tr, E_tr, X_va, T_va, E_va)
            risk = est.predict_risk(X_te)
            res = evaluate_model(est.name, risk, T_tr, E_tr, T_te, E_te,
                                 surv_fn=est.predict_survival_function,
                                 X_test=X_te, train_time=est.train_time)
            results.append(res)
            est.save()
        except Exception as e:
            logger.error("ExtraSurvivalTrees failed: %s", e)

        # DeepHit -- discrete-time non-proportional-hazards model
        try:
            from models import DeepHitModel
            dh = DeepHitModel()
            dh.fit(X_tr, T_tr, E_tr, X_va, T_va, E_va)
            if dh.model is not None:
                risk = dh.predict_risk(X_te)
                res = evaluate_model(dh.name, risk, T_tr, E_tr, T_te, E_te,
                                     surv_fn=dh.predict_survival_function,
                                     X_test=X_te,
                                     train_time=dh.train_time)
                results.append(res)
                dh.save()
        except Exception as e:
            logger.error("DeepHit failed: %s", e)

    # Results
    if results:
        metrics_df = save_metrics_table(results)
        try:
            plot_model_comparison(metrics_df)
            plot_training_times(metrics_df)
        except Exception as e:
            logger.warning("Results plot failed: %s", e)

    elapsed = time.time() - t_start
    logger.info("\nDone in %.1fs  |  outputs -> %s  |  figures -> %s",
                elapsed, out_dir, fig_dir)


if __name__ == "__main__":
    main()
