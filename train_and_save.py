#!/usr/bin/env python3
"""
train_and_save.py — run this ONCE (e.g. in Google Colab) to train the agents on the CAIR-CVD dataset
and save everything the Streamlit app needs into `model_artifacts.joblib`.

It reproduces the notebook "Agentic AI in Heart Disease Prediction (UI_1 version)" end-to-end:
  Pipelines 1-2  data loading + preprocessing                                   (via hd_core.py)
  Step 9         model comparison + RFECV (the best model by F1 drives RFE)
  Step 10        stratified splits (70/30, 80/20, 85/15); RFECV is fitted on the split where that model scored the
                 best F1 (on unscaled data) and its feature selection is applied to every split;
                 5-fold cross-validation data uses a separate RFECV on a plain 85/15 split
  Pipeline 3     Diagnostic Agent A — Stacking: Random Forest + Gradient Boosting + neural network (CairTinyNN)
                                      with a logistic-regression meta-learner
                 Diagnostic Agent B — soft Voting: CatBoost + Random Forest + XGBoost + SVM + Logistic Regression
  Pipeline 4     Supervisory Agent: reliability scores and fusion weights from the three splits + the 5-fold
                 cross-validation mean; fused decision evaluated on the splits and on the k folds
  Pipeline 5     SHAP (KernelExplainer) explaining the most reliable agent, trained on the RFE-selected features

Usage
-----
  python train_and_save.py --data "/content/drive/MyDrive/Research Project/Dataset/CAIR_CVD_2025_Dataset.csv"

Outputs (in --outdir, default: current folder)
  model_artifacts.joblib   trained agents + preprocessing + RFE results + supervisor + k-fold + SHAP explainer
  requirements.txt         library versions pinned to the ones used for training (for deployment)

Needs PyTorch to TRAIN (Colab has it). The saved model does not: the neural network is frozen into an
equivalent NumPy version (hd_nn.NumpyCairTinyNN), verified numerically, so the app runs without PyTorch.
"""
from __future__ import annotations

import argparse
import platform
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (GradientBoostingClassifier, RandomForestClassifier, StackingClassifier,
                              VotingClassifier)
from sklearn.feature_selection import RFECV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import hd_core as core
from hd_nn import SklearnCairTinyNN

warnings.filterwarnings("ignore")

AGENT_A = "Stacking Ensemble Agent"
AGENT_B = "Voting Ensemble Agent"
CANDIDATES = ("random_forest", "xgboost", "svm", "catboost", "gradient_boosting", "logistic_regression")
RFE_MODELS = ("random_forest", "xgboost", "catboost", "gradient_boosting", "logistic_regression")  # RFECV needs importances/coefs
METRICS = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
SHAP_BACKGROUND_K = 50          # k-means summary of the training data, as in the notebook


# ---------------------------------------------------------------------------------------------
# Resampling (only used when the classes are imbalanced; not triggered for the CAIR-CVD dataset)
# ---------------------------------------------------------------------------------------------
def resample_if_needed(X, y, seed: int, imbalance: bool):
    if not imbalance:
        return X, y
    from imblearn.over_sampling import SMOTE
    from imblearn.under_sampling import TomekLinks
    X, y = TomekLinks().fit_resample(X, y)
    return SMOTE(random_state=seed).fit_resample(X, y)


# ---------------------------------------------------------------------------------------------
# Step 9 — model comparison + RFE / RFECV (settings identical to the notebook)
# ---------------------------------------------------------------------------------------------
def make_selector(name: str, seed: int, n_est: int):
    """The single model that is compared, and (if it wins) drives RFECV."""
    from catboost import CatBoostClassifier
    from xgboost import XGBClassifier
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=n_est, n_jobs=-1, random_state=seed)
    if name == "xgboost":
        return XGBClassifier(n_estimators=n_est, eval_metric="mlogloss", random_state=seed, verbosity=0)
    if name == "svm":
        return SVC(probability=True, kernel="rbf", random_state=seed)
    if name == "catboost":
        return CatBoostClassifier(iterations=n_est, verbose=0, random_state=seed, allow_writing_files=False)
    if name == "gradient_boosting":
        return GradientBoostingClassifier(n_estimators=n_est, random_state=seed)
    if name == "logistic_regression":
        return LogisticRegression(max_iter=300, random_state=seed)
    raise ValueError(f"Unknown model name: {name}")


def compare_single_models(X_tr, X_te, y_tr, y_te, seed: int, n_est: int) -> pd.DataFrame:
    """The notebook's 'find the best model by F1' step, evaluated for ALL six candidates."""
    rows = []
    for name in CANDIDATES:
        m = make_selector(name, seed, n_est)
        m.fit(X_tr, y_tr)
        pred = m.predict(X_te)
        rows.append({"model": name, "accuracy": accuracy_score(y_te, pred),
                     "f1_score": f1_score(y_te, pred, average="weighted", zero_division=0)})
    return pd.DataFrame(rows)


def choose_selector(cmp: pd.DataFrame, requested: str) -> tuple[str, str]:
    """Best F1 among the models RFECV can use. (The RBF-kernel SVM can be compared but has no feature
    importances, so it can never drive RFECV; the notebook would crash if it ever won.)"""
    overall_best = str(cmp.loc[cmp["f1_score"].idxmax(), "model"])
    capable = cmp[cmp["model"].isin(RFE_MODELS)].reset_index(drop=True)
    best_capable = str(capable.loc[capable["f1_score"].idxmax(), "model"])
    if requested == "auto":
        print(f"  RFE selector: '{best_capable}' (best F1 among the models RFE can use)")
        if overall_best not in RFE_MODELS:
            print(f"  note: '{overall_best}' scored highest overall but cannot be used by RFE (no feature importances).")
        return best_capable, overall_best
    print(f"  RFE selector: '{requested}' (forced with --selector)")
    return requested, overall_best


def run_rfecv(estimator, X: pd.DataFrame, y) -> dict:
    """RFECV exactly as in the notebook: step=1, 5-fold stratified CV, accuracy scoring."""
    rfecv = RFECV(estimator=estimator, step=1, cv=StratifiedKFold(5), scoring="accuracy", n_jobs=-1)
    rfecv.fit(X, y)
    cols = list(X.columns)
    support = np.asarray(rfecv.support_, dtype=bool)
    curve = None
    cv = getattr(rfecv, "cv_results_", None)
    if cv is not None and "mean_test_score" in cv:
        mean, std = np.asarray(cv["mean_test_score"]), np.asarray(cv["std_test_score"])
        nf = np.asarray(cv["n_features"]) if "n_features" in cv else np.arange(len(cols) - len(mean) + 1, len(cols) + 1)
        curve = pd.DataFrame({"n_features": nf, "mean_accuracy": mean, "std_accuracy": std}).sort_values("n_features")
    return {
        "n_features": int(rfecv.n_features_),
        "selected": [c for c, s in zip(cols, support) if s],
        "eliminated": [c for c, s in zip(cols, support) if not s],
        "ranking": {c: int(r) for c, r in zip(cols, rfecv.ranking_)},   # 1 = kept; higher = removed earlier
        "curve": curve,
    }


def describe_rfecv(title: str, r: dict, n_total: int):
    print(f"  {title}: kept {r['n_features']} of {n_total} features")
    print(f"     selected  : {r['selected']}")
    print(f"     eliminated: {r['eliminated'] or 'none'}")


# ---------------------------------------------------------------------------------------------
# Pipeline 3 — Diagnostic agents (configuration identical to the notebook)
# ---------------------------------------------------------------------------------------------
def build_stacking_agent(seed: int, n_est: int, input_dim: int, nn_epochs: int):
    """Diagnostic Agent A: Random Forest + Gradient Boosting + neural network -> logistic regression."""
    base = [
        ("random_forest", RandomForestClassifier(n_estimators=n_est, random_state=seed)),
        ("gradient_boosting", GradientBoostingClassifier(n_estimators=n_est, random_state=seed)),
        ("neural_network", SklearnCairTinyNN(input_dim=input_dim, epochs=nn_epochs, batch_size=8, lr=5e-4,
                                             random_state=seed)),
    ]
    return StackingClassifier(estimators=base, final_estimator=LogisticRegression(max_iter=2000, random_state=seed),
                              stack_method="predict_proba", passthrough=False, cv=5, n_jobs=-1)


def build_voting_agent(seed: int, n_est: int):
    """Diagnostic Agent B: soft voting (averaged probabilities) over CatBoost, RF, XGBoost, SVM, Logistic Regression."""
    from catboost import CatBoostClassifier
    from xgboost import XGBClassifier
    base = [
        ("catboost", CatBoostClassifier(iterations=n_est, verbose=0, random_state=seed, allow_writing_files=False)),
        ("random_forest", RandomForestClassifier(n_estimators=n_est, random_state=seed)),
        ("xgboost", XGBClassifier(n_estimators=n_est, eval_metric="mlogloss", random_state=seed, verbosity=0)),
        ("svm", SVC(probability=True, kernel="rbf", random_state=seed)),
        ("logistic_regression", LogisticRegression(max_iter=500, random_state=seed)),
    ]
    return VotingClassifier(estimators=base, voting="soft", n_jobs=-1)


def build_agent(name: str, seed: int, n_est: dict, input_dim: int, nn_epochs: int):
    if name == AGENT_A:
        return build_stacking_agent(seed, n_est["stack"], input_dim, nn_epochs)
    return build_voting_agent(seed, n_est["vote"])


def evaluate(model, Xtr, ytr, Xte, yte):
    """Fit, then score on the held-out set (same metric bundle as the notebook's model_evaluation)."""
    model.fit(Xtr, ytr)
    pred, proba = model.predict(Xte), model.predict_proba(Xte)
    m = {
        "accuracy": accuracy_score(yte, pred),
        "precision": precision_score(yte, pred, average="weighted", zero_division=0),
        "recall": recall_score(yte, pred, average="weighted", zero_division=0),
        "f1_score": f1_score(yte, pred, average="weighted", zero_division=0),
    }
    try:
        m["roc_auc"] = roc_auc_score(yte, proba[:, 1])
    except Exception:
        m["roc_auc"] = np.nan
    return model, m, pred, proba


def freeze_neural_net(agent, X_check):
    """Swap the fitted PyTorch network inside an agent (Agent A) for its NumPy twin, and prove the agent's
    probabilities did not change. Returns the max absolute probability difference (0.0 if no network inside)."""
    before = agent.predict_proba(X_check)
    names = [n for n, _ in agent.estimators]
    for i, est in enumerate(agent.estimators_):
        if isinstance(est, SklearnCairTinyNN):
            twin = est.to_numpy()
            agent.estimators_[i] = twin
            agent.named_estimators_[names[i]] = twin
    after = agent.predict_proba(X_check)
    return float(np.abs(before - after).max())


# ---------------------------------------------------------------------------------------------
# Pipeline 4 — k-fold cross-validation, reliability, fusion
# ---------------------------------------------------------------------------------------------
def iter_kfold_data(data: pd.DataFrame, features: list[str], seed: int, imbalance: bool, n_splits: int):
    """Stratified k-fold data exactly as the notebook's `data_partitioning_kfold_split` builds it: the RFE-selected
    `features` only; resampling (only if imbalanced) and scaling are fitted on the training folds only, and the
    validation fold is never resampled. Yields (fold_no, X_train, y_train, X_val, y_val)."""
    X_full, y_full = data[features], data["col_target"]
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold_no, (tr, va) in enumerate(skf.split(X_full, y_full), start=1):
        Xtr, Xva = X_full.iloc[tr], X_full.iloc[va]
        ytr, yva = y_full.iloc[tr], y_full.iloc[va]
        Xtr, ytr = resample_if_needed(Xtr, ytr, seed, imbalance)
        sc = StandardScaler()
        Xtr_s = pd.DataFrame(sc.fit_transform(Xtr), columns=features, index=Xtr.index)
        Xva_s = pd.DataFrame(sc.transform(Xva), columns=features, index=Xva.index)
        yield fold_no, Xtr_s, ytr, Xva_s, yva


def kfold_cross_validation(data: pd.DataFrame, features: list[str], seed: int, imbalance: bool, n_splits: int,
                           n_est: dict, nn_epochs: int):
    """5-fold cross-validation of both agents on the RFE-selected `features`. Also keeps every fold's predictions
    so the fused (supervisory) decision can be evaluated per fold without training anything twice."""
    rows, fold_preds = [], []
    for fold_no, Xtr_s, ytr, Xva_s, yva in iter_kfold_data(data, features, seed, imbalance, n_splits):
        print(f"  Fold {fold_no}/{n_splits}: train={len(Xtr_s):4d} | validation={len(Xva_s):4d} "
              f"| train balance={np.bincount(ytr)} | validation balance={np.bincount(yva)}")
        entry = {"y_val": yva.to_numpy()}
        for agent in (AGENT_A, AGENT_B):
            try:
                _, m, pred, proba = evaluate(build_agent(agent, seed, n_est, len(features), nn_epochs),
                                             Xtr_s, ytr, Xva_s, yva)
                entry[agent] = (pred, proba)
            except Exception as e:                      # one failure must not stop the whole run
                print(f"     ! {agent} failed on fold {fold_no}: {e}")
                m = {k: np.nan for k in METRICS}
                entry[agent] = None
            rows.append({"Fold": fold_no, "Agent": agent, **m})
        fold_preds.append(entry)
    folds = pd.DataFrame(rows)
    grouped = folds.groupby("Agent")[METRICS]
    mean_df = grouped.mean().sort_values("f1_score", ascending=False)
    std_df = grouped.std(ddof=1).loc[mean_df.index]
    kfold = {"n_splits": n_splits, "folds": folds, "mean": mean_df, "std": std_df,
             "features": list(features), "n_features": len(features)}
    return kfold, fold_preds


def supervise(performance_df, results, experiments):
    """Reliability = mean F1 / (1 + std F1) over every evaluation in `performance_df` (as in the notebook)."""
    rows = []
    for agent in performance_df["Agent"].unique():
        sub = performance_df[performance_df["Agent"] == agent]
        mean_f1, std_f1 = sub["f1_score"].mean(), sub["f1_score"].std(ddof=0)
        rows.append({
            "Agent": agent,
            "Mean Accuracy": sub["accuracy"].mean(), "Std Accuracy": sub["accuracy"].std(ddof=0),
            "Mean F1": mean_f1, "Std F1": std_f1, "Mean ROC-AUC": sub["roc_auc"].mean(),
            "Reliability Score": mean_f1 / (1.0 + std_f1 + 1e-6),
        })
    summary = pd.DataFrame(rows).sort_values("Reliability Score", ascending=False).reset_index(drop=True)
    w = summary.set_index("Agent")["Reliability Score"]
    weights = {a: float(w[a] / w.sum()) for a in w.index}

    fused_rows = []
    for split, exp in experiments.items():
        a, b = results[split][AGENT_A], results[split][AGENT_B]
        fused = weights[AGENT_A] * a["y_proba"] + weights[AGENT_B] * b["y_proba"]
        pred, yte = np.argmax(fused, axis=1), exp["y_test"]
        fused_rows.append({
            "Experiment": split,
            "accuracy": accuracy_score(yte, pred),
            "precision": precision_score(yte, pred, average="weighted", zero_division=0),
            "recall": recall_score(yte, pred, average="weighted", zero_division=0),
            "f1_score": f1_score(yte, pred, average="weighted", zero_division=0),
            "roc_auc": roc_auc_score(yte, fused[:, 1]),
            "agent_agreement": float((a["y_pred"] == b["y_pred"]).mean()),
        })
    return summary, weights, pd.DataFrame(fused_rows)


def fused_kfold(fold_preds, weights) -> dict:
    """Fused (supervisory) decision on every validation fold: mean and std (population, like np.std in the notebook)."""
    rows = []
    for e in fold_preds:
        if e.get(AGENT_A) is None or e.get(AGENT_B) is None:
            continue
        (pa, proa), (pb, prob) = e[AGENT_A], e[AGENT_B]
        fused = weights[AGENT_A] * proa + weights[AGENT_B] * prob
        pred, y = np.argmax(fused, axis=1), e["y_val"]
        rows.append({"accuracy": accuracy_score(y, pred),
                     "precision": precision_score(y, pred, average="weighted", zero_division=0),
                     "recall": recall_score(y, pred, average="weighted", zero_division=0),
                     "f1_score": f1_score(y, pred, average="weighted", zero_division=0),
                     "agent_agreement": float((pa == pb).mean())})
    df = pd.DataFrame(rows)
    return {"n_folds": len(df), "mean": df.mean().to_dict(), "std": df.std(ddof=0).to_dict(), "per_fold": df}


# ---------------------------------------------------------------------------------------------
# Pipeline 5 — SHAP (KernelExplainer) on the most reliable agent, trained on the RFE-selected features
# ---------------------------------------------------------------------------------------------
def class1_shap(sv) -> np.ndarray:
    """Normalise the shapes SHAP returns to a 2-D (samples, features) array for class 1."""
    a = np.asarray(sv[1] if isinstance(sv, list) and len(sv) > 1 else (sv[0] if isinstance(sv, list) else sv))
    return a[..., -1] if a.ndim == 3 else a


def build_explainer(best_agent, features, X_tr, y_tr, X_te, seed, n_est, nn_epochs, shap_rows, shap_nsamples):
    """The notebook refits the best agent on the unscaled RFE-selected features of a plain 85/15 split, summarises the
    training data with k-means, and explains the agent's predict_proba with Kernel SHAP."""
    agent = build_agent(best_agent, seed, n_est, len(features), nn_epochs)
    Xtr_sel, Xte_sel = X_tr[features], X_te[features]
    agent.fit(Xtr_sel.to_numpy(), y_tr)                      # numpy: Kernel SHAP calls predict_proba with arrays
    drift = freeze_neural_net(agent, Xte_sel.to_numpy()[:50])
    if drift > 1e-4:
        sys.exit("NumPy conversion of the neural network (SHAP agent) does not match PyTorch — aborting.")
    nsamples = "auto" if not shap_nsamples else int(shap_nsamples)
    importance = None
    try:
        import shap
        explainer = shap.KernelExplainer(agent.predict_proba, shap.kmeans(Xtr_sel, SHAP_BACKGROUND_K))
        rows = Xte_sel.iloc[:shap_rows]
        print(f"  Kernel SHAP on {len(rows)} validation rows (nsamples={nsamples}) — this is the slow step...")
        np.random.seed(0)
        sv = class1_shap(explainer.shap_values(rows.to_numpy(), nsamples=nsamples, silent=True))
        importance = (pd.DataFrame({"feature": features, "mean_abs_shap": np.abs(sv).mean(axis=0)})
                      .sort_values("mean_abs_shap", ascending=False).reset_index(drop=True))
    except Exception as e:                                        # SHAP is optional
        print(f"  (SHAP importance skipped: {e})")
    return {"kind": "kernel", "name": best_agent, "agent_name": best_agent, "model": agent,
            "features": list(features), "input": "unscaled",
            "background": Xtr_sel.reset_index(drop=True), "kmeans_k": SHAP_BACKGROUND_K,
            "nsamples": nsamples, "shap_rows": int(len(Xte_sel.iloc[:shap_rows])),
            "global_importance": importance}


# ---------------------------------------------------------------------------------------------
def build_schema(df: pd.DataFrame, cat_cols: list[str]) -> dict:
    """What the app needs to build its input form (values observed in the cleaned training data)."""
    schema = {}
    order = {**core._MAPS['low_mod_high'], **core._MAPS['low_inter_high'], **core._MAPS['bp_category']}
    for c in df.columns:
        if c == 'col_target':
            continue
        if c in cat_cols:
            cats = [str(x) for x in df[c].dropna().unique()]
            cats = sorted(cats, key=lambda x: (order.get(x.lower(), 99), x))
            schema[c] = {"type": "categorical", "categories": cats, "mode": str(df[c].mode().iloc[0])}
        else:
            s = df[c].dropna()
            schema[c] = {"type": "numeric", "min": float(s.min()), "max": float(s.max()),
                         "median": float(s.median()), "p05": float(s.quantile(.05)),
                         "p95": float(s.quantile(.95))}
    return schema


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="path to the CAIR-CVD CSV dataset")
    ap.add_argument("--outdir", default=".", help="where to write model_artifacts.joblib")
    ap.add_argument("--selector", default="auto", choices=["auto", *RFE_MODELS],
                    help="model that drives RFECV. 'auto' (default) = the model with the best F1 among those RFECV "
                         "can use (the notebook's corrected best-model loop). Or force one model by name.")
    ap.add_argument("--reliability", default="splits-and-kfold-mean",
                    choices=["splits-and-kfold-mean", "splits-and-folds", "splits"],
                    help="which evaluations feed the supervisor's reliability scores and fusion weights. "
                         "'splits-and-kfold-mean' (default, the latest notebook) = the 3 train/test splits plus the "
                         "k-fold MEAN row. 'splits-and-folds' = the 3 splits plus each of the 5 folds. "
                         "'splits' = the 3 splits only.")
    ap.add_argument("--deploy-split", default="85/15", choices=["70/30", "80/20", "85/15"],
                    help="which split's trained agents are deployed in the app (default 85/15: largest training set)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--target", default=None, help="target column, only if it isn't auto-detected")
    ap.add_argument("--nn-epochs", type=int, default=10, help="neural-network epochs inside Agent A (notebook: 10)")
    ap.add_argument("--kfold", type=int, default=5, help="number of stratified CV folds (notebook: 5)")
    ap.add_argument("--shap-rows", type=int, default=100,
                    help="validation rows used for the global SHAP ranking (notebook: 100; fewer = faster)")
    ap.add_argument("--shap-nsamples", type=int, default=500,
                    help="Kernel SHAP samples per explanation, also used for each patient in the app "
                         "(notebook: SHAP's default of ~2,000; use 0 for that default, slower)")
    ap.add_argument("--quick", action="store_true",
                    help="fast dry-run (tiny trees, 5 epochs, little SHAP) just to check the pipeline works; do NOT deploy this model")
    args = ap.parse_args()

    # notebook values: Agent A trees 100, Agent B trees/iterations 500, selector models 300
    n_est = {"stack": 100, "vote": 500, "selector": 300}
    if args.quick:
        n_est = {k: 40 for k in n_est}
        args.nn_epochs, args.shap_rows, args.shap_nsamples = 5, 12, 150
    t0 = time.time()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    try:
        import torch
        torch_version = str(torch.__version__)      # plain str: a TorchVersion object would make the saved file need PyTorch
    except ImportError:
        sys.exit("PyTorch is required to TRAIN the CairTinyNN agent (it is NOT needed to run the app). "
                 "Colab has it pre-installed; locally run: pip install torch")

    print("== Pipeline 1: dataset ==")
    df = pd.read_csv(args.data)
    print(f"  loaded {df.shape[0]} rows x {df.shape[1]} columns from {args.data}")

    print("== Pipeline 2: preprocessing ==")
    print("Step 1  standardise column names")
    df = core.standardize_dataset_columns(df)
    df = core.check_target_column(df, args.target)
    print("Step 2  class balance check (on the raw data, as in the notebook)")
    imbalance = core.target_dist_check(df)
    print("  class imbalance found -> Tomek + SMOTE oversampling" if imbalance else "  no significant class imbalance")
    print("Step 3  duplicate records");             df = core.deduplicated(df)
    print("Step 4  unreasonable values");           df = core.unreasonable_values(df)
    print("Step 5  cross-fill duplicate features"); df = core.cross_filling_dup(df)
    print("Step 5b cross-fill calculated features"); df = core.cross_filling_calc(df)
    print("Step 6  remove duplicate features");     df = core.remove_dup_features(df)

    df['col_target'] = pd.to_numeric(df['col_target'], errors='raise').astype(int)
    if df['col_target'].nunique() != 2:
        sys.exit("This app supports a BINARY target (CVD Risk Level). "
                 f"Found classes: {sorted(df['col_target'].unique())}")
    classes = sorted(df['col_target'].unique())

    print("Checking which inputs the app can calculate itself")
    derived, bpcat_labels = core.validate_derivations(df)

    print("Step 7  KNN imputation")
    df_imp, knn_state = core.knn_imputation(df)
    schema = build_schema(df, knn_state["cat_cols"])   # observed values BEFORE imputation

    print("Step 8  encode categories")
    spec = core.fit_encoding_spec(df_imp, knn_state["cat_cols"])
    feats = core.apply_encoding(df_imp.drop(columns=['col_target']), spec)
    df_enc = feats.assign(col_target=df_imp['col_target'].values)

    # ---- Step 9: model comparison + RFECV ------------------------------------------------------
    print("Step 9  feature selection: the best model by F1 drives RFECV (step=1, 5-fold CV, accuracy scoring)")
    data_cv = df_enc.drop(columns=['col_risk_score'], errors='ignore')       # leakage guard, as in the notebook
    all_features = [c for c in data_cv.columns if c != 'col_target']
    y_all = data_cv['col_target']
    # model comparison split: plain (non-stratified) 85/15 with random_state=42, as in feature_selection()
    Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(data_cv[all_features], y_all, test_size=0.15, random_state=42)
    Xc_rs, yc_rs = resample_if_needed(Xc_tr, yc_tr, args.seed, imbalance)
    cmp = compare_single_models(Xc_rs, Xc_te, yc_rs, yc_te, args.seed, n_est["selector"])
    print("  single-model comparison (F1 on the held-out part of the selection split):")
    print(cmp.round(4).to_string(index=False))
    selector_name, overall_best = choose_selector(cmp, args.selector)

    # RFECV split for the k-fold data and for SHAP: plain 85/15 with random_state=SEED (identical when SEED=42)
    if args.seed == 42:
        Xs_tr, Xs_te, ys_tr, ys_te, Xs_rs, ys_rs = Xc_tr, Xc_te, yc_tr, yc_te, Xc_rs, yc_rs
    else:
        Xs_tr, Xs_te, ys_tr, ys_te = train_test_split(data_cv[all_features], y_all, test_size=0.15, random_state=args.seed)
        Xs_rs, ys_rs = resample_if_needed(Xs_tr, ys_tr, args.seed, imbalance)
    sel_B = run_rfecv(make_selector(selector_name, args.seed, n_est["selector"]), Xs_rs, ys_rs)
    describe_rfecv("RFECV on the plain 85/15 split (used for cross-validation + SHAP)", sel_B, len(all_features))

    # ---- Step 10: splits; RFECV on the best split --------------------------------------------
    print("Step 10 stratified train/test splits")
    experiments, feature_names = core.data_partitioning(df_enc, args.seed, imbalance)
    assert feature_names == all_features, "feature order mismatch between splits and RFE"
    print(f"  all model features ({len(feature_names)}): {feature_names}")
    print(f"  the selector model ('{selector_name}') is scored on every split (all features, unscaled) to find the best split")
    split_rows = []
    for split, exp in experiments.items():
        m = make_selector(selector_name, args.seed, n_est["selector"])
        m.fit(exp["X_train_raw"], exp["y_train"])
        pred = m.predict(exp["X_test_raw"])
        split_rows.append({"Split": split, "Accuracy": accuracy_score(exp["y_test"], pred),
                           "F1-Score": f1_score(exp["y_test"], pred, average="weighted", zero_division=0)})
    split_f1 = pd.DataFrame(split_rows)
    print(split_f1.round(4).to_string(index=False))
    best_split = str(split_f1.loc[split_f1["F1-Score"].idxmax(), "Split"])
    print(f"  RFECV for the diagnostic agents is fitted on the {best_split} training split (best F1) and applied to every split")
    sel_C = run_rfecv(make_selector(selector_name, args.seed, n_est["selector"]),
                      experiments[best_split]["X_train_raw"], experiments[best_split]["y_train"])
    sel_C["fit_on"] = f"{best_split} training split (the split where the selector scored the best F1)"
    sel_C["split_f1"] = split_f1
    describe_rfecv("RFECV for the agents", sel_C, len(feature_names))
    agent_features = list(sel_C["selected"])
    print(f"  -> diagnostic agents are trained on {len(agent_features)} features: {agent_features}")

    print("== Pipeline 3: diagnostic agents ==")
    results, rows, fitted = {}, [], {}
    for split, exp in experiments.items():
        results[split] = {}
        Xtr, Xte = exp["X_train"][agent_features], exp["X_test"][agent_features]
        for agent in (AGENT_A, AGENT_B):
            t1 = time.time()
            model, m, pred, proba = evaluate(build_agent(agent, args.seed, n_est, len(agent_features), args.nn_epochs),
                                             Xtr, exp["y_train"], Xte, exp["y_test"])
            results[split][agent] = {"y_pred": pred, "y_proba": proba}
            fitted[(split, agent)] = model
            rows.append({"Experiment": split, "Agent": agent, **m})
            print(f"  {split} | {agent:24s} Acc={m['accuracy']:.4f} F1={m['f1_score']:.4f} "
                  f"AUC={m['roc_auc']:.4f}  ({time.time() - t1:.0f}s)")
    performance = (pd.DataFrame(rows)[["Experiment", "Agent"] + METRICS]
                   .sort_values(["Agent", "Experiment"]).reset_index(drop=True))

    print("== Pipeline 4: supervisory agent ==")
    print(f"-- {args.kfold}-fold stratified cross-validation on the {len(sel_B['selected'])} RFE-selected features --")
    kfold, fold_preds = kfold_cross_validation(data_cv, sel_B["selected"], args.seed, imbalance, args.kfold,
                                               n_est, args.nn_epochs)
    kview = pd.DataFrame({m: [f"{kfold['mean'].loc[a, m]:.4f} ± {kfold['std'].loc[a, m]:.4f}" for a in kfold['mean'].index]
                          for m in METRICS}, index=kfold['mean'].index)
    print(kview.to_string())

    if args.reliability == "splits-and-kfold-mean":
        kmean = kfold["mean"].reset_index().assign(Experiment="K-Fold (Mean)")[["Experiment", "Agent"] + METRICS]
        reliability_df, n_kfold_rows = pd.concat([performance, kmean], ignore_index=True), 1
        print(f"-- reliability & fusion (from {len(experiments)} splits + the k-fold mean = {len(experiments) + 1} evaluations per agent) --")
    elif args.reliability == "splits-and-folds":
        fold_rows = kfold["folds"].assign(Experiment=lambda d: "Fold " + d["Fold"].astype(int).astype(str))
        reliability_df, n_kfold_rows = pd.concat([performance, fold_rows[["Experiment", "Agent"] + METRICS]], ignore_index=True), kfold["n_splits"]
        print(f"-- reliability & fusion (from {len(experiments)} splits + {kfold['n_splits']} folds = {len(experiments) + kfold['n_splits']} evaluations per agent) --")
    else:
        reliability_df, n_kfold_rows = performance, 0
        print(f"-- reliability & fusion (from the {len(experiments)} splits only) --")
    summary, weights, fused = supervise(reliability_df, results, experiments)
    best_agent = str(summary.iloc[0]["Agent"])
    print(summary.round(4).to_string(index=False))
    print(f"  fusion weights: { {k: round(v, 3) for k, v in weights.items()} }  | most reliable agent: {best_agent}")
    print(fused.round(4).to_string(index=False))
    fkf = fused_kfold(fold_preds, weights)
    print(f"  fused decision over {fkf['n_folds']} folds: " + ", ".join(
        f"{k} {fkf['mean'][k]:.4f} (± {fkf['std'][k]:.4f})" for k in ("accuracy", "f1_score", "agent_agreement")))

    dep = args.deploy_split
    print(f"== Freezing the neural network for deployment ({dep} split) ==")
    d_stack, d_vote = fitted[(dep, AGENT_A)], fitted[(dep, AGENT_B)]
    drift = freeze_neural_net(d_stack, experiments[dep]["X_test"][agent_features])
    print(f"  PyTorch -> NumPy conversion: max |change in Agent A probability| = {drift:.2e}")
    if drift > 1e-4:
        sys.exit("NumPy conversion of the neural network does not match PyTorch — aborting.")

    print(f"== Pipeline 5: interpretation (Kernel SHAP on the most reliable agent: {best_agent}) ==")
    if imbalance:     # the notebook's SHAP step does not resample, so its RFECV can differ from sel_B
        sel_E = run_rfecv(make_selector(selector_name, args.seed, n_est["selector"]), Xs_tr, ys_tr)
    else:
        sel_E = sel_B
    interp = build_explainer(best_agent, sel_E["selected"], Xs_tr, ys_tr.to_numpy(), Xs_te, args.seed, n_est,
                             args.nn_epochs, args.shap_rows, args.shap_nsamples)
    print(f"  SHAP agent: {best_agent} refitted on {len(sel_E['selected'])} RFE-selected features (unscaled, plain 85/15 split)")

    import sklearn, xgboost, catboost
    versions = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                "scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__,
                "catboost": catboost.__version__, "joblib": joblib.__version__, "torch (training only)": torch_version}
    try:
        import shap
        versions["shap"] = shap.__version__
    except Exception:
        pass

    artifact = {
        "meta": {
            "dataset_file": Path(args.data).name, "n_rows": int(len(df_enc)), "n_features": len(feature_names),
            "n_agent_features": len(agent_features), "agents_use_rfe": True,
            "seed": args.seed, "deploy_split": dep, "n_estimators": n_est,
            "nn_epochs": args.nn_epochs, "kfold_splits": args.kfold, "quick_run": bool(args.quick),
            "classes": [int(c) for c in classes], "positive_class": int(classes[-1]),
            "class_balance": {int(k): float(v) for k, v in df_enc['col_target'].value_counts(normalize=True).items()},
            "class_imbalance_fixed": imbalance, "trained_at": time.strftime("%Y-%m-%d %H:%M"),
            "versions": versions, "format_version": 3,
        },
        "prep": {**knn_state, "encoding_spec": spec, "feature_names": feature_names,
                 "agent_features": agent_features,
                 "scaler": experiments[dep]["scaler"], "schema": schema,
                 "derived": derived, "bpcat_labels": bpcat_labels},
        "rfe": {"selector": selector_name, "selector_requested": args.selector, "overall_best_model": overall_best,
                "selector_comparison": cmp, "all_features": list(feature_names),
                "agents_use_rfe": True,
                "agent_features": agent_features,
                "selection": sel_B,          # RFECV on the plain 85/15 split -> cross-validation (+ SHAP)
                "agents": sel_C,             # RFECV on the best split's training data -> diagnostic agents
                "explainer_features": list(sel_E["selected"]),
                "kfold_features": list(sel_B["selected"])},
        "agents": {AGENT_A: d_stack, AGENT_B: d_vote},
        "supervisor": {"weights": weights, "summary": summary, "fused_metrics": fused, "kfold": kfold,
                       "fused_kfold": fkf, "best_agent": best_agent,
                       "reliability_source": args.reliability,
                       "n_splits_used": len(experiments), "n_kfold_rows_used": n_kfold_rows},
        "performance": performance,
        "explainer": interp,
    }
    out = outdir / "model_artifacts.joblib"
    joblib.dump(artifact, out, compress=3)

    pins = ["numpy", "pandas", "scikit-learn", "xgboost", "catboost", "joblib", "shap"]
    lines = ["streamlit>=1.50"] + [f"{p}=={versions[p]}" for p in pins if p in versions]
    (outdir / "requirements.txt").write_text("\n".join(lines) + "\n")

    print("\n" + "=" * 70)
    print(f"Saved {out}  ({out.stat().st_size / 1e6:.1f} MB)")
    print(f"Saved {outdir / 'requirements.txt'}  (library versions pinned to this environment; no PyTorch needed)")
    print(f"IMPORTANT: when deploying, choose Python {'.'.join(platform.python_version().split('.')[:2])} "
          "so the saved models load exactly as trained.")
    if args.quick:
        print("NOTE: this was a --quick dry-run. Re-run without --quick to produce the model you deploy.")
    print(f"Total time: {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
