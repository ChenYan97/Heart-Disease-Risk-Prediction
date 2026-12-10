#!/usr/bin/env python3
"""
train_and_save.py — run this ONCE (e.g. in Google Colab) to train the agents on the CAIR-CVD dataset
and save everything the Streamlit app needs into `model_artifacts.joblib`.

It reproduces the notebook "Agentic AI in Heart Disease Prediction (UI version)" end-to-end:
  Pipelines 1-2  data loading + preprocessing                          (via hd_core.py)
  Step 9         Recursive Feature Elimination with cross-validation (RFECV)
  Pipeline 3     Diagnostic Agent A — Stacking: Random Forest + Gradient Boosting + neural network (CairTinyNN)
                                      with a logistic-regression meta-learner
                 Diagnostic Agent B — soft Voting: CatBoost + Random Forest + XGBoost + SVM + Logistic Regression
                 both trained on the RFE-selected features and evaluated on three splits (70/30, 80/20, 85/15)
  Pipeline 4     Supervisory Agent: 5-fold stratified cross-validation (on the RFE-selected features); reliability
                 scores and fusion weights from the three splits AND the five folds (8 evaluations per agent)
  Pipeline 5     SHAP interpretation (selector model, trained on the RFE-selected features)

Usage
-----
  python train_and_save.py --data "/content/drive/MyDrive/Research Project/Dataset/CAIR_CVD_2025_Dataset.csv"

Outputs (in --outdir, default: current folder)
  model_artifacts.joblib   trained agents + preprocessing + RFE results + supervisor + k-fold + explainer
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
TREE_MODELS = ("random_forest", "xgboost", "catboost", "gradient_boosting")   # usable by RFECV + TreeExplainer
METRICS = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]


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
# Step 11 — RFE / RFECV (settings identical to the notebook)
# ---------------------------------------------------------------------------------------------
def make_selector(name: str, seed: int, n_est: int):
    """The single model that drives RFE (and later explains the prediction with SHAP)."""
    from catboost import CatBoostClassifier
    from xgboost import XGBClassifier
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=n_est, n_jobs=-1, random_state=42)
    if name == "xgboost":
        return XGBClassifier(n_estimators=n_est, eval_metric="mlogloss", random_state=seed, verbosity=0)
    if name == "svm":
        return SVC(probability=True, kernel="rbf", random_state=seed)
    if name == "catboost":
        return CatBoostClassifier(iterations=n_est, verbose=0, random_state=seed, allow_writing_files=False)
    if name == "gradient_boosting":
        return GradientBoostingClassifier(n_estimators=n_est, random_state=seed)
    raise ValueError(f"Unknown model name: {name}")


def compare_single_models(X_tr, X_te, y_tr, y_te, seed: int, n_est: int) -> pd.DataFrame:
    """The notebook's 'find the best model by F1' step, evaluated for ALL five models."""
    rows = []
    for name in ("random_forest", "xgboost", "svm", "catboost", "gradient_boosting"):
        m = make_selector(name, seed, n_est)
        m.fit(X_tr, y_tr)
        pred = m.predict(X_te)
        rows.append({"model": name, "accuracy": accuracy_score(y_te, pred),
                     "f1_score": f1_score(y_te, pred, average="weighted", zero_division=0)})
    return pd.DataFrame(rows)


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
    probabilities did not change. Returns the max absolute probability difference."""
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
# Pipeline 4 — Supervisory agent: k-fold cross-validation, reliability, fusion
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
    """5-fold cross-validation of both agents on the RFE-selected `features` (the notebook's k-fold experiment)."""
    builders = {
        AGENT_A: lambda: build_stacking_agent(seed, n_est["stack"], len(features), nn_epochs),
        AGENT_B: lambda: build_voting_agent(seed, n_est["vote"]),
    }
    rows = []
    for fold_no, Xtr_s, ytr, Xva_s, yva in iter_kfold_data(data, features, seed, imbalance, n_splits):
        print(f"  Fold {fold_no}/{n_splits}: train={len(Xtr_s):4d} | validation={len(Xva_s):4d} "
              f"| train balance={np.bincount(ytr)} | validation balance={np.bincount(yva)}")
        for agent, build in builders.items():
            try:
                _, m, _, _ = evaluate(build(), Xtr_s, ytr, Xva_s, yva)
            except Exception as e:                      # one failure must not stop the whole run
                print(f"     ! {agent} failed on fold {fold_no}: {e}")
                m = {k: np.nan for k in METRICS}
            rows.append({"Fold": fold_no, "Agent": agent, **m})
    folds = pd.DataFrame(rows)
    grouped = folds.groupby("Agent")[METRICS]
    mean_df = grouped.mean().sort_values("f1_score", ascending=False)
    std_df = grouped.std(ddof=1).loc[mean_df.index]
    return {"n_splits": n_splits, "folds": folds, "mean": mean_df, "std": std_df,
            "features": list(features), "n_features": len(features)}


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


# ---------------------------------------------------------------------------------------------
# Pipeline 5 — SHAP on the selector model, trained on the RFE-selected (unscaled) features
# ---------------------------------------------------------------------------------------------
def class1_shap(sv) -> np.ndarray:
    """Normalise the shapes SHAP returns to a 2-D (samples, features) array for class 1."""
    a = np.asarray(sv[1] if isinstance(sv, list) and len(sv) > 1 else (sv[0] if isinstance(sv, list) else sv))
    return a[..., -1] if a.ndim == 3 else a


def build_explainer(selector_name, features, X_tr, y_tr, X_te, seed, n_est):
    model = make_selector(selector_name, seed, n_est)
    model.fit(X_tr[features], y_tr)
    importance = None
    try:
        import shap
        sample = X_te[features].sample(min(150, len(X_te)), random_state=seed)
        sv = class1_shap(shap.TreeExplainer(model).shap_values(sample))
        importance = (pd.DataFrame({"feature": features, "mean_abs_shap": np.abs(sv).mean(axis=0)})
                      .sort_values("mean_abs_shap", ascending=False).reset_index(drop=True))
    except Exception as e:                                        # SHAP is optional
        print(f"  (SHAP importance skipped: {e})")
    return {"name": selector_name, "model": model, "features": list(features), "input": "unscaled",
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
    ap.add_argument("--selector", default="auto", choices=["auto", "gradient_boosting"],
                    help="model that drives RFE. 'auto' (default) = the model with the best F1 on the selection split, "
                         "among the models RFE can use (Random Forest, XGBoost, CatBoost, Gradient Boosting); this is the "
                         "corrected best-model loop. 'gradient_boosting' reproduces the notebook's old, buggy loop, which "
                         "only ever recorded the LAST model in its list.")
    ap.add_argument("--reliability", default="splits-and-folds", choices=["splits-and-folds", "splits"],
                    help="which evaluations feed the supervisor's reliability scores and fusion weights. "
                         "'splits-and-folds' (default) = the 3 train/test splits plus the actual per-fold cross-validation "
                         "results (the corrected performance_df_k_fold). 'splits' = the 3 splits only (the notebook's old "
                         "behaviour, where performance_df_k_fold was a copy of the split results).")
    ap.add_argument("--deploy-split", default="85/15", choices=["70/30", "80/20", "85/15"],
                    help="which split's trained agents are deployed in the app (default 85/15: largest training set)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--target", default=None, help="target column, only if it isn't auto-detected")
    ap.add_argument("--nn-epochs", type=int, default=10, help="neural-network epochs inside Agent A (notebook: 10)")
    ap.add_argument("--kfold", type=int, default=5, help="number of stratified CV folds (notebook: 5)")
    ap.add_argument("--quick", action="store_true",
                    help="fast dry-run (tiny trees, 10 epochs) just to check the pipeline works; do NOT deploy this model")
    args = ap.parse_args()

    # notebook values: Agent A trees 100, Agent B trees/iterations 500, RFE selector & SHAP model 300
    n_est = {"stack": 100, "vote": 500, "selector": 300}
    if args.quick:
        n_est = {k: 40 for k in n_est}
        args.nn_epochs = 5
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
    print("Step 6  cross-fill calculated features"); df = core.cross_filling_calc(df)
    print("Step 7  remove duplicate features");     df = core.remove_dup_features(df)

    df['col_target'] = pd.to_numeric(df['col_target'], errors='raise').astype(int)
    if df['col_target'].nunique() != 2:
        sys.exit("This app supports a BINARY target (CVD Risk Level). "
                 f"Found classes: {sorted(df['col_target'].unique())}")
    classes = sorted(df['col_target'].unique())

    print("Checking which inputs the app can calculate itself")
    derived, bpcat_labels = core.validate_derivations(df)

    print("Step 8  KNN imputation")
    df_imp, knn_state = core.knn_imputation(df)
    schema = build_schema(df, knn_state["cat_cols"])   # observed values BEFORE imputation

    print("Step 9  encode categories")
    spec = core.fit_encoding_spec(df_imp, knn_state["cat_cols"])
    feats = core.apply_encoding(df_imp.drop(columns=['col_target']), spec)
    df_enc = feats.assign(col_target=df_imp['col_target'].values)

    # ---- Step 9: RFE -------------------------------------------------------------------------
    print("Step 9  feature selection with RFECV (step=1, 5-fold CV, accuracy scoring)")
    data_cv = df_enc.drop(columns=['col_risk_score'], errors='ignore')       # leakage guard, as in the notebook
    all_features = [c for c in data_cv.columns if c != 'col_target']
    # the notebook's selection split: plain (non-stratified) 85/15 with random_state=42
    Xs_tr, Xs_te, ys_tr, ys_te = train_test_split(data_cv[all_features], data_cv['col_target'],
                                                  test_size=0.15, random_state=42)
    Xs_rs, ys_rs = resample_if_needed(Xs_tr, ys_tr, args.seed, imbalance)

    cmp = compare_single_models(Xs_rs, Xs_te, ys_rs, ys_te, args.seed, n_est["selector"])
    print("  single-model comparison used to choose the RFE selector (F1 on the selection split):")
    print(cmp.round(4).to_string(index=False))
    # RFE needs feature importances, so the (RBF) SVM can be compared but never used as the selector.
    rfe_capable = cmp[cmp["model"].isin(TREE_MODELS)].reset_index(drop=True)
    true_best = str(rfe_capable.loc[rfe_capable["f1_score"].idxmax(), "model"])
    overall_best = str(cmp.loc[cmp["f1_score"].idxmax(), "model"])
    if args.selector == "auto":
        selector_name = true_best
        print(f"  RFE selector: '{selector_name}' (best F1 among the models RFE can use)")
        if overall_best not in TREE_MODELS:
            print(f"  note: '{overall_best}' scored highest overall but cannot be used by RFE (no feature importances).")
    else:
        selector_name = "gradient_boosting"
        print(f"  RFE selector: '{selector_name}' (--selector gradient_boosting = the notebook's OLD buggy loop). "
              f"The corrected loop would pick '{true_best}'.")

    sel_B = run_rfecv(make_selector(selector_name, args.seed, n_est["selector"]), Xs_rs, ys_rs)
    describe_rfecv("RFECV on the selection split (used for cross-validation + SHAP)", sel_B, len(all_features))

    print("Step 10 stratified train/test splits")
    experiments, feature_names = core.data_partitioning(df_enc, args.seed, imbalance)
    assert feature_names == all_features, "feature order mismatch between splits and RFE"
    print(f"  all model features ({len(feature_names)}): {feature_names}")

    # ---- which features do the diagnostic agents get? ------------------------------------------
    first = next(iter(experiments))
    print(f"RFECV for the diagnostic agents (fit once on the {first} training split, applied to every split — as in the notebook)")
    sel_C = run_rfecv(make_selector(selector_name, args.seed, n_est["selector"]),
                      experiments[first]["X_train"], experiments[first]["y_train"])
    describe_rfecv("RFECV for the agents", sel_C, len(feature_names))
    agent_features = list(sel_C["selected"])
    sel_C["fit_on"] = f"{first} training split"
    print(f"  -> diagnostic agents are trained on {len(agent_features)} features: {agent_features}")

    print("== Pipeline 3: diagnostic agents ==")
    results, rows, fitted = {}, [], {}
    for split, exp in experiments.items():
        results[split] = {}
        Xtr, Xte = exp["X_train"][agent_features], exp["X_test"][agent_features]
        builders = (
            (AGENT_A, lambda: build_stacking_agent(args.seed, n_est["stack"], len(agent_features), args.nn_epochs)),
            (AGENT_B, lambda: build_voting_agent(args.seed, n_est["vote"])),
        )
        for agent, build in builders:
            t1 = time.time()
            model, m, pred, proba = evaluate(build(), Xtr, exp["y_train"], Xte, exp["y_test"])
            results[split][agent] = {"y_pred": pred, "y_proba": proba}
            fitted[(split, agent)] = model
            rows.append({"Experiment": split, "Agent": agent, **m})
            print(f"  {split} | {agent:24s} Acc={m['accuracy']:.4f} F1={m['f1_score']:.4f} "
                  f"AUC={m['roc_auc']:.4f}  ({time.time() - t1:.0f}s)")
    performance = (pd.DataFrame(rows)[["Experiment", "Agent"] + METRICS]
                   .sort_values(["Agent", "Experiment"]).reset_index(drop=True))

    print("== Pipeline 4: supervisory agent ==")
    print(f"-- {args.kfold}-fold stratified cross-validation on the {len(sel_B['selected'])} RFE-selected features --")
    kfold = kfold_cross_validation(data_cv, sel_B["selected"], args.seed,
                                   imbalance, args.kfold, n_est, args.nn_epochs)
    kview = pd.DataFrame({m: [f"{kfold['mean'].loc[a, m]:.4f} ± {kfold['std'].loc[a, m]:.4f}" for a in kfold['mean'].index]
                          for m in METRICS}, index=kfold['mean'].index)
    print(kview.to_string())
    if args.reliability == "splits-and-folds":
        fold_rows = kfold["folds"].assign(Experiment=lambda d: "Fold " + d["Fold"].astype(int).astype(str))
        reliability_df = pd.concat([performance, fold_rows[["Experiment", "Agent"] + METRICS]], ignore_index=True)
        print(f"-- reliability & fusion (from {len(experiments)} splits + {kfold['n_splits']} folds = "
              f"{len(experiments) + kfold['n_splits']} evaluations per agent) --")
    else:
        reliability_df = performance
        print(f"-- reliability & fusion (from the {len(experiments)} splits only: --reliability splits) --")
    summary, weights, fused = supervise(reliability_df, results, experiments)
    print(summary.round(4).to_string(index=False))
    print(f"  fusion weights: { {k: round(v, 3) for k, v in weights.items()} }")
    print(fused.round(4).to_string(index=False))

    dep = args.deploy_split
    print(f"== Freezing the neural network for deployment ({dep} split) ==")
    d_stack, d_vote = fitted[(dep, AGENT_A)], fitted[(dep, AGENT_B)]
    drift = freeze_neural_net(d_stack, experiments[dep]["X_test"][agent_features])
    print(f"  PyTorch -> NumPy conversion: max |change in Agent A probability| = {drift:.2e}")
    if drift > 1e-4:
        sys.exit("NumPy conversion of the neural network does not match PyTorch — aborting.")

    print("== Pipeline 5: interpretation ==")
    if imbalance:     # the notebook's SHAP step does not resample, so its RFECV can differ from sel_B
        sel_E = run_rfecv(make_selector(selector_name, args.seed, n_est["selector"]), Xs_tr, ys_tr)
    else:
        sel_E = sel_B
    interp = build_explainer(selector_name, sel_E["selected"], Xs_tr, ys_tr, Xs_te, args.seed, n_est["selector"])
    print(f"  SHAP model: {selector_name} on {len(sel_E['selected'])} RFE-selected features")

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
            "versions": versions,
        },
        "prep": {**knn_state, "encoding_spec": spec, "feature_names": feature_names,
                 "agent_features": agent_features,
                 "scaler": experiments[dep]["scaler"], "schema": schema,
                 "derived": derived, "bpcat_labels": bpcat_labels},
        "rfe": {"selector": selector_name, "selector_requested": args.selector, "true_best_selector": true_best,
                "selector_comparison": cmp, "all_features": list(feature_names),
                "agents_use_rfe": True,
                "agent_features": agent_features,
                "selection": sel_B,          # RFECV on the selection split -> cross-validation + SHAP
                "agents": sel_C,             # RFECV on the first training split -> diagnostic agents (None if all features)
                "explainer_features": list(sel_E["selected"]),
                "kfold_features": list(sel_B["selected"])},
        "agents": {AGENT_A: d_stack, AGENT_B: d_vote},
        "supervisor": {"weights": weights, "summary": summary, "fused_metrics": fused, "kfold": kfold,
                       "reliability_source": args.reliability,
                       "n_splits_used": len(experiments),
                       "n_folds_used": kfold["n_splits"] if args.reliability == "splits-and-folds" else 0},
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
