"""XGBoost workload classification + access-behaviour prediction."""
from __future__ import annotations

import pickle
from dataclasses import dataclass

import numpy as np
import xgboost as xgb
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold

from .config import CLASSES, N_CLASSES
from .features import N_DS_F, N_UNIT_F, Snapshot, featurize


def build_tables(traces):
    """Rows for the classifier (per dataset-epoch) and predictor (per unit-epoch)."""
    C_X, C_y, C_g = [], [], []
    U_base, U_ds, U_y, U_g, U_rows_ds = [], [], [], [], []
    for ti, tr in enumerate(traces):
        snaps = featurize(tr)
        for e, s in enumerate(snaps):
            for i, ds in enumerate(s.ds_names):
                lab = tr.labels[ds][e]
                if lab >= 0:
                    C_X.append(s.ds_X[i]); C_y.append(lab); C_g.append(ti)
            if e + 1 < len(snaps):
                nxt = tr.next_epoch_reads(e + 1)
                y = np.array([nxt.get(int(u), 0) for u in s.uids], dtype=float)
                U_base.append(s.unit_X); U_ds.append(s.ds_X[s.unit_ds]); U_y.append(y)
                U_g.append(np.full(len(y), ti))
                # per-row dataset-epoch key to look up OOF class probabilities
                U_rows_ds.append(np.stack([np.full(len(y), ti), np.full(len(y), e), s.unit_ds], 1))
    return (np.array(C_X), np.array(C_y), np.array(C_g),
            np.vstack(U_base), np.vstack(U_ds), np.concatenate(U_y), np.concatenate(U_g), np.vstack(U_rows_ds))


def _clf():
    return xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1, subsample=0.9,
                             colsample_bytree=0.9, objective="multi:softprob", num_class=N_CLASSES,
                             eval_metric="mlogloss", n_jobs=4, random_state=0, verbosity=0)


def _reg():
    return xgb.XGBRegressor(n_estimators=250, max_depth=5, learning_rate=0.08, subsample=0.9,
                            colsample_bytree=0.9, objective="reg:squarederror", n_jobs=4,
                            random_state=0, verbosity=0)


class WorkloadModels:
    def __init__(self):
        self.clf = None
        self.reg = None          # uses class probabilities
        self.reg_noprob = None   # ablation: no classifier output

    # --- training --------------------------------------------------------
    def fit(self, traces, log=print):
        C_X, C_y, C_g, Ub, Ud, Uy, Ug, Ukey = build_tables(traces)
        log(f"classifier rows={len(C_y)}  predictor rows={len(Uy)}")
        # out-of-fold class probabilities so the predictor never sees in-sample (overconfident) probs
        oof = np.zeros((len(C_y), N_CLASSES))
        for tr_i, te_i in GroupKFold(4).split(C_X, C_y, C_g):
            assert len(np.unique(C_y[tr_i])) == N_CLASSES, "every class must appear in each training fold"
            m = _clf().fit(C_X[tr_i], C_y[tr_i])
            oof[te_i] = m.predict_proba(C_X[te_i])
        assert len(np.unique(C_y)) == N_CLASSES
        self.clf = _clf().fit(C_X, C_y)
        # map OOF probs back onto predictor rows
        lookup = {}
        k = 0
        # rebuild keys of classifier rows
        keys = []
        for ti, tr in enumerate(traces):
            snaps = featurize(tr)
            for e, s in enumerate(snaps):
                for i, ds in enumerate(s.ds_names):
                    if tr.labels[ds][e] >= 0:
                        keys.append((ti, e, i))
        for key, row in zip(keys, oof):
            lookup[key] = row
        P = np.zeros((len(Uy), N_CLASSES))
        for r, (ti, e, i) in enumerate(Ukey):
            P[r] = lookup.get((int(ti), int(e), int(i)), np.full(N_CLASSES, 1.0 / N_CLASSES))
        X = np.hstack([Ub, Ud, P])
        self.reg = _reg().fit(X, np.log1p(Uy))
        self.reg_noprob = _reg().fit(np.hstack([Ub, Ud]), np.log1p(Uy))
        return self

    # --- inference -------------------------------------------------------
    def class_probs(self, snap: Snapshot) -> np.ndarray:
        if len(snap.ds_names) == 0:
            return np.zeros((0, N_CLASSES))
        return self.clf.predict_proba(snap.ds_X)

    def predict_rates(self, snap: Snapshot, probs: np.ndarray | None, use_classifier=True) -> np.ndarray:
        if len(snap.uids) == 0:
            return np.zeros(0)
        base = np.hstack([snap.unit_X, snap.ds_X[snap.unit_ds]])
        if use_classifier and probs is not None:
            X = np.hstack([base, probs[snap.unit_ds]])
            y = self.reg.predict(X)
        else:
            y = self.reg_noprob.predict(base)
        return np.clip(np.expm1(y), 0.0, None)

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path) -> "WorkloadModels":
        with open(path, "rb") as f:
            return pickle.load(f)


def evaluate_models(models: WorkloadModels, traces) -> dict:
    """Held-out evaluation of classifier and predictor (+ naive baselines)."""
    C_X, C_y, _, Ub, Ud, Uy, _, Ukey = build_tables(traces)
    pred = models.clf.predict(C_X)
    acc = accuracy_score(C_y, pred)
    maj = np.bincount(C_y).argmax()
    cm = confusion_matrix(C_y, pred, labels=list(range(N_CLASSES)))
    # predictor
    probs_rows = []
    P = np.zeros((len(Uy), N_CLASSES))
    # class probs per (trace, epoch, ds) computed from full classifier on the ds features
    cache = {}
    for ti, tr in enumerate(traces):
        for e, s in enumerate(featurize(tr)[:-1]):
            cache[(ti, e)] = models.class_probs(s)
    for r, (ti, e, i) in enumerate(Ukey):
        P[r] = cache[(int(ti), int(e))][int(i)]
    yhat = np.clip(np.expm1(models.reg.predict(np.hstack([Ub, Ud, P]))), 0, None)
    yhat_np = np.clip(np.expm1(models.reg_noprob.predict(np.hstack([Ub, Ud]))), 0, None)
    last = Ub[:, 0]            # u_reads in the epoch just ended
    ewma = Ub[:, 2]
    mae = lambda a: float(np.mean(np.abs(a - Uy)))
    rmse = lambda a: float(np.sqrt(np.mean((a - Uy) ** 2)))
    # AUC-ish: does the model rank next-epoch-active units first?
    from sklearn.metrics import roc_auc_score
    act = (Uy > 0).astype(int)
    return {
        "classifier_accuracy": float(acc),
        "classifier_macro_f1": float(f1_score(C_y, pred, average="macro")),
        "majority_baseline_accuracy": float(np.mean(C_y == maj)),
        "confusion_matrix": cm.tolist(),
        "n_classifier_rows": int(len(C_y)),
        "predictor": {
            "xgb": {"mae": mae(yhat), "rmse": rmse(yhat), "auc_active": float(roc_auc_score(act, yhat))},
            "xgb_no_class_probs": {"mae": mae(yhat_np), "rmse": rmse(yhat_np), "auc_active": float(roc_auc_score(act, yhat_np))},
            "last_epoch": {"mae": mae(last), "rmse": rmse(last), "auc_active": float(roc_auc_score(act, last + 1e-6 * ewma))},
            "ewma": {"mae": mae(ewma), "rmse": rmse(ewma), "auc_active": float(roc_auc_score(act, ewma))},
            "zero": {"mae": mae(np.zeros_like(Uy)), "rmse": rmse(np.zeros_like(Uy))},
            "n_rows": int(len(Uy)),
        },
    }
