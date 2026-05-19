"""
models.py - Survival models.
All hyperparameters are read from module-level names (imported from config).
In reactive-only mode, main.py patches those names before any model is
instantiated, so every model automatically uses the right settings.
MODELS
------
A) CoxPH              - linear baseline, lifelines
B) RSF                - Random Survival Forest, sksurv
C) XGBoost-Cox        - gradient-boosted Cox, xgboost
D) DeepSurv           - MLP with Cox partial-likelihood loss, PyTorch
E) ExtraSurvivalTrees -extremely randomised survival trees, sksurv
F) DeepHit            -discrete-time deep survival, pycox
"""

import logging
import pickle
import time
from typing import Optional

import numpy as np

from config import (
    COXPH_PENALIZER, DEEPHIT_CFG, DEEPSURV_CFG, EST_PARAMS,
    MODEL_DIR, RANDOM_SEED, RSF_PARAMS, XGB_PARAMS,
)
from features import sksurv_targets

logger = logging.getLogger(__name__)


# ── Shared utility ────────────────────────────────────────────────────────────

def _permutation_importance(
    model, X_val: np.ndarray, T_val: np.ndarray, E_val: np.ndarray,
    n_repeats: int = 3, max_features: Optional[int] = None,
) -> np.ndarray:
    """
    C-index-based permutation importance (in-process, no joblib).

    sklearn's parallel permutation_importance cannot pickle sksurv models on
    Windows.  This in-process loop avoids the issue while remaining correct.
    n_repeats=3 keeps runtime reasonable; raise it for publication-quality runs.
    """
    from sksurv.metrics import concordance_index_censored
    rng    = np.random.RandomState(RANDOM_SEED)
    E_bool = E_val.astype(bool)

    base_risk       = model.predict(X_val)
    base_c, *_      = concordance_index_censored(E_bool, T_val, base_risk)

    n_feat = X_val.shape[1]
    cols   = (np.arange(n_feat) if max_features is None
              else np.arange(min(n_feat, max_features)))

    importances = np.zeros(n_feat)
    X_perm = X_val.copy()
    for j in cols:
        original = X_perm[:, j].copy()
        deltas   = np.empty(n_repeats)
        for k in range(n_repeats):
            X_perm[:, j]  = rng.permutation(original)
            c, *_          = concordance_index_censored(
                E_bool, T_val, model.predict(X_perm))
            deltas[k]      = base_c - c
        X_perm[:, j]      = original
        importances[j]     = float(np.mean(deltas))
    return importances


# ── A) CoxPH ──────────────────────────────────────────────────────────────────

class CoxPHModel:
    name = "CoxPH"

    def __init__(self):
        from sksurv.linear_model import CoxPHSurvivalAnalysis
        # Switched from lifelines (Newton-Raphson) to sksurv (L-BFGS-B).
        # L-BFGS-B never inverts the Hessian directly, so it converges on
        # near-singular design matrices (small N, many OHE columns) where
        # Newton-Raphson produces NaN delta steps.
        # COXPH_PENALIZER is patched to 10.0 in reactive-only mode.
        self.model = CoxPHSurvivalAnalysis(
            alpha=COXPH_PENALIZER, ties="breslow", n_iter=200)
        self.train_time           = 0.0
        self.feature_importances_ = None

    def fit(self, X, T, E, feature_names=None):
        from features import sksurv_targets
        y  = sksurv_targets(T, E)
        t0 = time.time()
        try:
            self.model.fit(X, y)
        except Exception as exc:
            strong_pen = max(COXPH_PENALIZER * 10, 50.0)
            logger.warning("CoxPH alpha=%.1f failed (%s) -- "
                           "retrying with alpha=%.1f",
                           COXPH_PENALIZER, exc, strong_pen)
            from sksurv.linear_model import CoxPHSurvivalAnalysis
            self.model = CoxPHSurvivalAnalysis(
                alpha=strong_pen, ties="breslow", n_iter=500)
            self.model.fit(X, y)

        self.train_time           = time.time() - t0
        self.feature_importances_ = np.abs(self.model.coef_)

        from sksurv.metrics import concordance_index_censored
        ci, *_ = concordance_index_censored(
            y["event"], y["time"], self.predict_risk(X))
        logger.info("CoxPH fitted in %.2fs  (concordance=%.4f)",
                    self.train_time, ci)
        return self

    def predict_risk(self, X, feature_names=None):
        return self.model.predict(X)

    def predict_survival_function(self, X):
        return self.model.predict_survival_function(X)

    def save(self):
        with open(MODEL_DIR / "coxph.pkl", "wb") as f:
            pickle.dump(self.model, f)


# ── B) RSF ────────────────────────────────────────────────────────────────────

class RSFModel:
    name = "RSF"

    def __init__(self, **kwargs):
        from sksurv.ensemble import RandomSurvivalForest
        # RSF_PARAMS patched to REACTIVE_RSF_PARAMS in reactive-only mode.
        params      = {**RSF_PARAMS, **kwargs}
        self.model  = RandomSurvivalForest(**params)
        self.train_time           = 0.0
        self.feature_importances_ = None

    def fit(self, X, T, E, X_val=None, T_val=None, E_val=None):
        y  = sksurv_targets(T, E)
        t0 = time.time()
        self.model.fit(X, y)
        self.train_time = time.time() - t0
        logger.info("RSF fitted in %.2fs", self.train_time)

        if X_val is not None:
            logger.info("Computing RSF permutation importance...")
            self.feature_importances_ = _permutation_importance(
                self.model, X_val, T_val, E_val)
        return self

    def predict_risk(self, X):
        """Negate predicted mean event time so higher score = higher risk."""
        return -self.model.predict(X)

    def predict_survival_function(self, X):
        return self.model.predict_survival_function(X)

    def save(self):
        with open(MODEL_DIR / "rsf.pkl", "wb") as f:
            pickle.dump(self.model, f)


# ── C) XGBoost-Cox ────────────────────────────────────────────────────────────

class XGBCoxModel:
    name = "XGBoost-Cox"

    def __init__(self, **kwargs):
        import xgboost as xgb
        # XGB_PARAMS patched to REACTIVE_XGB_PARAMS in reactive-only mode.
        params      = {**XGB_PARAMS, **kwargs}
        self.model  = xgb.XGBRegressor(**params)
        self.train_time = 0.0

    def _labels(self, T, E):
        """
        XGBoost survival:cox label convention:
          observed event => positive duration
          censored       => negative duration
        All events are observed here, so all labels are positive.
        """
        labels        = T.copy().astype(float)
        labels[~E]    = -labels[~E]
        return labels

    def fit(self, X, T, E, X_val=None, T_val=None, E_val=None):
        y_tr     = self._labels(T, E)
        eval_set = ([(X_val, self._labels(T_val, E_val))]
                    if X_val is not None else None)
        t0 = time.time()
        self.model.fit(X, y_tr, eval_set=eval_set, verbose=False)
        self.train_time = time.time() - t0
        logger.info("XGBoost-Cox fitted in %.2fs", self.train_time)
        return self

    @property
    def feature_importances_(self):
        return self.model.feature_importances_

    def predict_risk(self, X):
        return self.model.predict(X)

    def save(self):
        self.model.save_model(str(MODEL_DIR / "xgb_cox.json"))


# ── D) DeepSurv ───────────────────────────────────────────────────────────────

class DeepSurvModel:
    name = "DeepSurv"

    def __init__(self):
        self.model      = None
        self.device     = None
        self.train_time = 0.0

    def _build(self, in_dim: int):
        import torch.nn as nn
        # DEEPSURV_CFG patched to REACTIVE_DEEPSURV_CFG in reactive-only mode.
        cfg    = DEEPSURV_CFG
        layers = []
        prev   = in_dim
        for h in cfg["hidden_dims"]:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h),
                       nn.ReLU(), nn.Dropout(cfg["dropout"])]
            prev = h
        layers.append(nn.Linear(prev, 1))
        return nn.Sequential(*layers)

    @staticmethod
    def _cox_loss(risk, T, E):
        """
        Negative Cox partial log-likelihood (Breslow tie approximation).
        Numerically stable: sort descending, use logcumsumexp for risk set.
        Guard against empty event sets to avoid 0/0.
        """
        import torch
        order      = torch.argsort(T, descending=True)
        risk       = risk[order].squeeze(-1)   # (-1) preserves batch dim
        E_s        = E[order].float()
        n_events   = E_s.sum()
        if n_events < 1:
            return torch.tensor(0.0, requires_grad=True)
        log_cumsum = torch.logcumsumexp(risk, dim=0)
        return -((risk - log_cumsum) * E_s).sum() / n_events

    def fit(self, X, T, E, X_val=None, T_val=None, E_val=None):
        try:
            import torch
            import torch.optim as optim
            from torch.utils.data import DataLoader, TensorDataset
        except ImportError:
            logger.warning("PyTorch not installed -- DeepSurv skipped.")
            return self

        cfg    = DEEPSURV_CFG
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        net    = self._build(X.shape[1]).to(device)
        opt    = optim.Adam(net.parameters(), lr=cfg["lr"],
                            weight_decay=1e-4)   # L2 reg on weights
        sched  = optim.lr_scheduler.ReduceLROnPlateau(
            opt, patience=5, factor=0.5, min_lr=1e-5)

        ds = TensorDataset(
            torch.tensor(X, dtype=torch.float32),
            torch.tensor(T, dtype=torch.float32),
            torch.tensor(E, dtype=torch.float32),
        )
        dl = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=True,
                        drop_last=False)

        best_val = float("inf")
        patience = 0
        t0       = time.time()

        for epoch in range(cfg["max_epochs"]):
            net.train()
            train_loss = 0.0
            for xb, tb, eb in dl:
                xb, tb, eb = xb.to(device), tb.to(device), eb.to(device)
                opt.zero_grad()
                loss = self._cox_loss(net(xb), tb, eb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                train_loss += loss.item()

            if X_val is not None:
                net.eval()
                with torch.no_grad():
                    xv = torch.tensor(X_val, dtype=torch.float32).to(device)
                    tv = torch.tensor(T_val, dtype=torch.float32).to(device)
                    ev = torch.tensor(E_val, dtype=torch.float32).to(device)
                    val_loss = self._cox_loss(net(xv), tv, ev).item()
                sched.step(val_loss)
                if val_loss < best_val:
                    best_val = val_loss
                    patience = 0
                    torch.save(net.state_dict(), MODEL_DIR / "_deepsurv_best.pt")
                else:
                    patience += 1
                    if patience >= cfg["patience"]:
                        logger.info("DeepSurv early stop at epoch %d", epoch)
                        break

            if epoch % 20 == 0:
                logger.info("  epoch %3d | train=%.4f", epoch, train_loss)

        best_pt = MODEL_DIR / "_deepsurv_best.pt"
        if best_pt.exists():
            net.load_state_dict(torch.load(best_pt, map_location=device,
                                           weights_only=True))

        self.model      = net
        self.device     = device
        self.train_time = time.time() - t0
        logger.info("DeepSurv fitted in %.2fs", self.train_time)
        return self

    def predict_risk(self, X):
        if self.model is None:
            return np.zeros(len(X))
        import torch
        self.model.eval()
        with torch.no_grad():
            Xt = torch.tensor(X, dtype=torch.float32).to(self.device)
            # reshape(-1) is safe for both single-sample and batch inputs;
            # squeeze() would collapse to 0-d on a single sample.
            return self.model(Xt).reshape(-1).cpu().numpy()

    def save(self):
        if self.model is not None:
            import torch
            torch.save(self.model.state_dict(), MODEL_DIR / "deepsurv_final.pt")


# ── E) ExtraSurvivalTrees ─────────────────────────────────────────────────────

class ExtraSurvivalTreesModel:
    name = "ExtraSurvivalTrees"

    def __init__(self):
        from sksurv.ensemble import ExtraSurvivalTrees
        # EST_PARAMS patched to REACTIVE_EST_PARAMS in reactive-only mode.
        self.model      = ExtraSurvivalTrees(**EST_PARAMS)
        self.train_time = 0.0
        self.feature_importances_ = None

    def fit(self, X, T, E, X_val=None, T_val=None, E_val=None):
        y  = sksurv_targets(T, E)
        t0 = time.time()
        self.model.fit(X, y)
        self.train_time = time.time() - t0
        logger.info("ExtraSurvivalTrees fitted in %.2fs", self.train_time)
        return self

    def predict_risk(self, X):
        return -self.model.predict(X)

    def predict_survival_function(self, X):
        return self.model.predict_survival_function(X)

    def save(self):
        with open(MODEL_DIR / "extra_surv_trees.pkl", "wb") as f:
            pickle.dump(self.model, f)


# ── F) DeepHit ────────────────────────────────────────────────────────────────

class DeepHitModel:
    """
    Discrete-time deep survival (pycox DeepHitSingle).
    Does NOT assume proportional hazards -- models the full event-time pmf.

    Key difference from DeepSurv: DeepHit outputs P(T = t_k) for each discrete
    time bin, so it can capture non-proportional and non-monotone hazards.
    """
    name = "DeepHit"

    def __init__(self):
        # DEEPHIT_CFG patched to REACTIVE_DEEPHIT_CFG in reactive-only mode.
        self.model      = None
        self.train_time = 0.0

    def fit(self, X, T, E, X_val=None, T_val=None, E_val=None):
        try:
            import torchtuples as tt
            from pycox.models import DeepHitSingle
        except ImportError:
            logger.warning("pycox not installed -- DeepHit skipped. "
                           "pip install pycox torchtuples")
            return self

        cfg      = DEEPHIT_CFG
        labtrans = DeepHitSingle.label_transform(cfg["num_durations"])
        y_tr     = labtrans.fit_transform(T.astype("float32"),
                                          E.astype("float32"))

        net = tt.practical.MLPVanilla(
            X.shape[1],
            cfg["hidden_dims"],
            labtrans.out_features,
            True,               # batch_norm
            cfg["dropout"],
        )
        self._labtrans = labtrans
        m = DeepHitSingle(net, tt.optim.Adam(cfg["lr"]),
                          duration_index=labtrans.cuts)

        t0 = time.time()
        if X_val is not None:
            y_va = labtrans.transform(T_val.astype("float32"),
                                      E_val.astype("float32"))
            m.fit(X.astype("float32"), y_tr,
                  cfg["batch_size"], cfg["epochs"],
                  val_data=(X_val.astype("float32"), y_va),
                  callbacks=[tt.callbacks.EarlyStopping()],
                  verbose=False)
        else:
            m.fit(X.astype("float32"), y_tr,
                  cfg["batch_size"], cfg["epochs"], verbose=False)

        self.model      = m
        self.train_time = time.time() - t0
        logger.info("DeepHit fitted in %.2fs", self.train_time)
        return self

    def predict_risk(self, X):
        if self.model is None:
            return np.zeros(len(X))
        surv = self.model.predict_surv_df(X.astype("float32"))
        # 1 - mean survival probability = expected event probability
        return 1.0 - surv.values.mean(axis=0)

    def predict_survival_function(self, X):
        """
        Return per-subject S_i(t) callables compatible with compute_ibs().
        pycox predict_surv_df: shape (n_time_cuts, n_subjects), index = times.
        We wrap each column as a linear-interpolation function.
        """
        if self.model is None:
            return [lambda t: np.ones(len(np.atleast_1d(t)))
                    for _ in range(len(X))]
        surv_df = self.model.predict_surv_df(X.astype("float32"))
        times   = surv_df.index.values.astype(float)
        fns     = []
        for i in range(surv_df.shape[1]):
            vals = surv_df.iloc[:, i].values.astype(float)
            # default argument binding captures _t and _v per iteration
            fns.append(lambda t, _t=times, _v=vals: np.interp(
                np.atleast_1d(t).astype(float), _t, _v,
                left=1.0, right=float(_v[-1]),
            ))
        return fns

    def save(self):
        if self.model is not None:
            import torch
            torch.save(self.model.net.state_dict(), MODEL_DIR / "deephit.pt")
