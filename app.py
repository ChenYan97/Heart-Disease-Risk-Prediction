"""
🫀 Agentic AI Heart Disease Risk Assessment — Streamlit front-end (CAIR-CVD dataset)
Diagnostic Agent A (stacking: Random Forest + Gradient Boosting + neural network → logistic regression)
Diagnostic Agent B (soft voting: CatBoost + Random Forest + XGBoost + SVM + Logistic Regression)
        →  Supervisory Agent (reliability-weighted fusion, validated with 5-fold cross-validation)
        →  Kernel SHAP explanation of the most reliable agent
Feature selection: Recursive Feature Elimination (RFECV). The form only asks for the inputs the final model
actually uses, so features RFE removed are never requested.
Requires `model_artifacts.joblib` produced by `train_and_save.py`.
"""
from __future__ import annotations

from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

import hd_core as core

ARTIFACT_PATH = Path(__file__).parent / "model_artifacts.joblib"

# ---- presentation settings (easy to tweak) -------------------------------------------------
BAND_LOW, BAND_HIGH = 0.35, 0.65          # <35% lower · 35-65% borderline · >65% higher
AGENT_DISAGREE_GAP = 0.15                 # flag when the two agents' probabilities differ by > 15 points
GREEN, AMBER, RED = "#2b8a3e", "#e8890c", "#e03131"

AGENT_A, AGENT_B = "Stacking Ensemble Agent", "Voting Ensemble Agent"
AGENT_DESC = {
    AGENT_A: "Random Forest + Gradient Boosting + neural network → logistic-regression meta-learner",
    AGENT_B: "CatBoost + Random Forest + XGBoost + SVM + Logistic Regression, soft voting (averaged probabilities)",
}

# Friendly labels / help for known columns. Unknown columns fall back to an auto-generated label.
FIELD_META = {
    "col_sex": dict(label="Sex", help="Biological sex."),
    "col_age": dict(label="Age", unit="years", model_unit="years"),
    "col_height_m": dict(label="Height", unit="cm", model_unit="m"),
    "col_weight": dict(label="Weight", unit="kg", model_unit="kg"),
    "col_abd": dict(label="Abdominal circumference", unit="cm", model_unit="cm",
                    help="Waist measured around the abdomen at navel level."),
    "col_systolic_bp": dict(label="Systolic blood pressure", unit="mmHg", model_unit="mmHg",
                            help="The higher (top) number of a blood-pressure reading."),
    "col_diastolic_bp": dict(label="Diastolic blood pressure", unit="mmHg", model_unit="mmHg",
                             help="The lower (bottom) number of a blood-pressure reading."),
    "col_chol": dict(label="Total cholesterol", model_unit="mg/dL"),
    "col_hdl": dict(label="HDL cholesterol", model_unit="mg/dL", help="'Good' cholesterol."),
    "col_ldl": dict(label="LDL cholesterol", model_unit="mg/dL", help="'Bad' cholesterol (estimated LDL on a lab report)."),
    "col_fbs": dict(label="Fasting blood sugar", model_unit="mg/dL"),
    "col_smoking": dict(label="Smoking status"),
    "col_diabetes": dict(label="Diabetes status"),
    "col_phy_act": dict(label="Physical activity level"),
    "col_family_hist": dict(label="Family history of CVD", help="Close relative with cardiovascular disease."),
    "col_bpcat": dict(label="Blood pressure category"),
    "col_bmi": dict(label="Body mass index (BMI)", model_unit="kg/m²"),
    "col_wthr": dict(label="Waist-to-height ratio"),
}

# ---------------------------------------------------------------------------------------------
# Cosmetic relabelling of dropdown text — no retraining needed.
# Whatever raw text your CSV uses for a category (e.g. "Y"/"N") still has to be matched exactly
# against what the model was trained on, so the *underlying value* must stay the same; this only
# changes what the user SEES in the dropdown. Add one entry per (column, raw value) you want to
# relabel. Keys are case-insensitive; anything not listed here falls back to Title Case of the
# raw text (e.g. an unmapped "elevated" -> "Elevated").
# To relabel a new column: add a line below, e.g. "col_my_column": {"0": "No", "1": "Yes"}.
CATEGORY_DISPLAY: dict[str, dict[str, str]] = {
    "col_smoking":     {"y": "Yes", "n": "No"},
    "col_diabetes":    {"y": "Yes", "n": "No"},
    "col_family_hist": {"y": "Yes", "n": "No"},
    "col_sex":         {"f": "Female", "m": "Male"},
}


def display_value(col: str, raw) -> str:
    """Map a raw stored category value to what the user sees. Used by the dropdown itself plus
    everywhere a chosen category is echoed back (the SHAP chart and the 'values used' table)."""
    if not isinstance(raw, str):
        return raw
    return CATEGORY_DISPLAY.get(col, {}).get(raw.strip().lower(), raw.strip().title())
FORM_GROUPS = [
    ("👤 About you", ["col_sex", "col_age"]),
    ("📏 Body measurements", ["col_height_m", "col_weight", "col_abd"]),
    ("🩸 Blood pressure", ["col_systolic_bp", "col_diastolic_bp", "col_bpcat"]),
    ("🧪 Blood tests", ["col_chol", "col_hdl", "col_ldl", "col_fbs"]),
    ("🚬 Lifestyle & history", ["col_smoking", "col_diabetes", "col_phy_act", "col_family_hist"]),
]
REQUIRED_NUMERIC = {"col_age", "col_height_m", "col_weight", "col_systolic_bp", "col_diastolic_bp"}
INT_COLS = {"col_age", "col_systolic_bp", "col_diastolic_bp"}
LIPIDS, GLUCOSE = {"col_chol", "col_hdl", "col_ldl"}, {"col_fbs"}
MGDL_PER_MMOL = {"lipid": 38.67, "glucose": 18.016}

st.set_page_config(page_title="Heart Disease Risk · Agentic AI", page_icon="🫀", layout="wide")
st.markdown("""
<style>
.hd-card{border:1px solid rgba(128,128,128,.28);background:rgba(128,128,128,.07);border-radius:14px;padding:1.2rem 1.4rem}
.hd-kicker{font-size:.85rem;opacity:.7;text-transform:uppercase;letter-spacing:.06em}
.hd-big{font-size:3.6rem;font-weight:800;line-height:1.05}
.hd-label{font-size:1.25rem;font-weight:650;margin-bottom:.8rem}
.hd-track{position:relative;height:12px;border-radius:8px;background:linear-gradient(90deg,#2b8a3e 0%,#2b8a3e 30%,#e8890c 50%,#e03131 70%,#e03131 100%)}
.hd-marker{position:absolute;top:-5px;width:6px;height:22px;background:#fff;border:2px solid #222;border-radius:4px;transform:translateX(-50%)}
.hd-scale{display:flex;justify-content:space-between;font-size:.75rem;opacity:.6;margin-top:.35rem}
.hd-note{font-size:.9rem;opacity:.85;margin-top:.7rem}
</style>
""", unsafe_allow_html=True)


# =============================================================================================
# Loading
# =============================================================================================
@st.cache_resource(show_spinner="Loading trained agents…")
def load_artifacts():
    return joblib.load(ARTIFACT_PATH)


def stop_with_setup_help(err: Exception | None = None):
    if not ARTIFACT_PATH.exists():
        st.error("The trained model file `model_artifacts.joblib` was not found next to `app.py`.")
        st.markdown("Run **`train_and_save.py`** once on the CAIR-CVD dataset (see README.md), then place the "
                    "generated `model_artifacts.joblib` in the same folder as `app.py`.")
    else:
        st.error("The trained model file `model_artifacts.joblib` could not be loaded.")
        if err is not None:
            st.code(f"{type(err).__name__}: {err}")
        st.info("If this is a version error, run the app with the same Python version and the pinned "
                "`requirements.txt` that `train_and_save.py` generated together with the model file.")
    st.stop()


st.title("🫀 Heart Disease Risk Assessment")
st.caption("Agentic AI · Diagnostic Agents + Supervisory Agent · with SHAP explanations")

if not ARTIFACT_PATH.exists():
    stop_with_setup_help()
try:
    ART = load_artifacts()
except Exception as e:  # noqa: BLE001
    stop_with_setup_help(e)

_REQUIRED = {"": ["meta", "prep", "agents", "supervisor", "performance", "explainer"],
             "meta": ["positive_class", "deploy_split", "trained_at", "n_rows", "n_features", "dataset_file"],
             "prep": ["knn_cols", "cat_cols", "encoders", "imputer", "encoding_spec", "feature_names", "scaler",
                      "schema", "derived", "bpcat_labels"],
             "supervisor": ["weights", "summary", "fused_metrics"],
             "explainer": ["model"]}
_missing = [(f"{sec}." if sec else "") + k for sec, keys in _REQUIRED.items() for k in keys
            if k not in (ART if not sec else ART.get(sec, {}))]
if _missing:
    st.error("This `model_artifacts.joblib` was created by an older or different version of `train_and_save.py` "
             "and is not compatible with this `app.py`.")
    st.markdown("**Fix:** re-run the *latest* `train_and_save.py` on your dataset, then replace `model_artifacts.joblib` "
                "(and `requirements.txt`) with the new files.")
    st.code("Missing: " + ", ".join(_missing))
    st.stop()

META, PREP, SUP = ART["meta"], ART["prep"], ART["supervisor"]
SCHEMA = PREP["schema"]
POS = META["positive_class"]
RESULT_KEY = "result"

# ---- Feature selection (RFE): work out which inputs this trained model really needs --------------
RFE = ART.get("rfe")                                   # None for models trained before RFE was added
ALL_FEATS = PREP["feature_names"]
AGENT_FEATS = PREP.get("agent_features", ALL_FEATS)    # columns the two diagnostic agents were trained on
EXPLAINER = ART["explainer"]
EXPL_FEATS = EXPLAINER.get("features", ALL_FEATS)      # columns of the SHAP explanation model
USED_FEATS = [f for f in ALL_FEATS if f in set(AGENT_FEATS) | set(EXPL_FEATS)]
UNUSED_FEATS = [f for f in ALL_FEATS if f not in USED_FEATS]
_DERIVED_FROM = {"col_bmi": ["col_weight", "col_height_m"], "col_wthr": ["col_abd", "col_height_m"],
                 "col_bpcat": ["col_systolic_bp", "col_diastolic_bp"]}


def base_col(feat: str) -> str:
    """Source column of a model feature (a one-hot column such as col_sex_m comes from col_sex)."""
    for c, r in PREP["encoding_spec"].items():
        if r["kind"] == "ohe" and feat.startswith(c + "_"):
            return c
    return feat


USED_BASE = list(dict.fromkeys(base_col(f) for f in USED_FEATS))
_needed: set[str] = set()
for _b in USED_BASE:
    if _b in PREP["derived"]:
        _needed.update(_DERIVED_FROM.get(_b, []))       # a calculated field needs the inputs it is calculated from
    else:
        _needed.add(_b)
INPUT_COLS = [c for c in PREP["knn_cols"]
              if c in _needed and c not in PREP["derived"] and c not in core.UNAVAILABLE_AT_INFERENCE]


# =============================================================================================
# Helpers: labels, units, widgets
# =============================================================================================
def label_of(col: str) -> str:
    if col in FIELD_META:
        return FIELD_META[col]["label"]
    return col.removeprefix("col_").replace("_", " ").strip().capitalize()


def pretty_feature(feat: str) -> str:
    for col, rule in PREP["encoding_spec"].items():
        if rule["kind"] == "ohe" and feat.startswith(col + "_"):
            if len(rule["categories"]) == 2:           # binary (e.g. sex): the chosen value is shown after "="
                return label_of(col)
            return f"{label_of(col)}: {feat[len(col) + 1:]}"
    return label_of(feat)


def display_spec(col: str, units: str):
    """(factor, unit text, step): display value = model value × factor."""
    if col == "col_height_m":
        return 100.0, "cm", 1.0
    if units == "mmol/L" and col in LIPIDS:
        return 1 / MGDL_PER_MMOL["lipid"], "mmol/L", 0.1
    if units == "mmol/L" and col in GLUCOSE:
        return 1 / MGDL_PER_MMOL["glucose"], "mmol/L", 0.1
    return 1.0, FIELD_META.get(col, {}).get("model_unit", ""), 1.0


def wkey(col: str, units: str) -> str:
    return f"in::{col}::{units if (col in LIPIDS or col in GLUCOSE) else '-'}"


def fmt_num(x: float) -> str:
    return f"{x:.0f}" if abs(x - round(x)) < 0.05 else f"{x:.1f}" if abs(x) >= 10 else f"{x:.2f}"


def render_field(col: str, units: str):
    """Draw one input widget; return the value in MODEL units (or None if blank)."""
    meta, spec = FIELD_META.get(col, {}), SCHEMA[col]
    key = wkey(col, units)
    if spec["type"] == "categorical":
        return st.selectbox(label_of(col), spec["categories"], index=None, key=key,
                            placeholder="Select…", help=meta.get("help"),
                            format_func=lambda v: display_value(col, v))

    fac, unit, step = display_spec(col, units)
    lo, hi = core.PLAUSIBLE_RANGES.get(col, (max(0.0, spec["min"] * 0.5), spec["max"] * 1.5))
    required = col in REQUIRED_NUMERIC
    typical = spec["median"] * fac
    is_int = col in INT_COLS
    label = f"{label_of(col)} ({unit})" if unit else label_of(col)
    if is_int:
        kw = dict(min_value=int(np.ceil(lo * fac)), max_value=int(hi * fac), step=1)
    else:
        kw = dict(min_value=round(lo * fac, 2), max_value=round(hi * fac, 2), step=step, format="%.1f")
    val = st.number_input(label, value=None, key=key, help=meta.get("help"),
                          placeholder=f"e.g. {fmt_num(typical)}" if required else "Optional", **kw)
    return None if val is None else float(val) / fac


def fill_example(units: str):
    for col in INPUT_COLS:
        sp = SCHEMA[col]
        if sp["type"] == "categorical":
            st.session_state[wkey(col, units)] = sp["mode"]
        else:
            fac, _, _ = display_spec(col, units)
            v = sp["median"] * fac
            st.session_state[wkey(col, units)] = int(round(v)) if col in INT_COLS else round(v, 1)


def clear_form(units: str):
    for col in INPUT_COLS:
        st.session_state[wkey(col, units)] = None
    st.session_state.pop(RESULT_KEY, None)


# =============================================================================================
# Prediction + explanation
# =============================================================================================
@st.cache_resource(show_spinner=False)
def _tree_explainer(_model, cache_key: str):          # only for model files saved by older versions
    import shap
    return shap.TreeExplainer(_model)


@st.cache_resource(show_spinner=False)
def _shap_background(_background: pd.DataFrame, k: int, cache_key: str):
    """k-means summary of the training data (as in the notebook); built once, then shared read-only."""
    import shap
    return shap.kmeans(_background, k)


def _class1(sv) -> np.ndarray:
    a = np.asarray(sv[1] if isinstance(sv, list) and len(sv) > 1 else (sv[0] if isinstance(sv, list) else sv))
    return (a[..., -1] if a.ndim == 3 else a)[0]


def value_text(feat: str, filled: pd.DataFrame) -> str:
    base = next((c for c, r in PREP["encoding_spec"].items()
                 if r["kind"] == "ohe" and feat.startswith(c + "_")), feat)
    if base not in filled.columns:
        return ""
    v = filled[base].iloc[0]
    if isinstance(v, str):
        return display_value(base, v)
    unit = FIELD_META.get(base, {}).get("model_unit", "")
    return f"{fmt_num(float(v))} {unit}".strip()


def explain(out: dict) -> pd.DataFrame | None:
    ex = EXPLAINER
    X = out["X_final"] if ex.get("input") == "unscaled" else out["X_scaled"]   # the explainer was fitted on unscaled values
    try:
        if ex.get("kind") == "kernel":       # Kernel SHAP on the most reliable agent, as in the notebook
            import shap
            bg = _shap_background(ex["background"], ex.get("kmeans_k", 50), f"{ex['name']}|{META['trained_at']}")
            explainer = shap.KernelExplainer(ex["model"].predict_proba, bg)   # a new one per call: safe for many users
            np.random.seed(0)                                                 # same patient -> same explanation
            sv = _class1(explainer.shap_values(X[EXPL_FEATS].to_numpy(), nsamples=ex.get("nsamples", 500), silent=True))
        else:                                # explainers saved by older versions: TreeExplainer on one model
            expl = _tree_explainer(ex["model"], f"{ex['name']}|{META['trained_at']}")
            sv = _class1(expl.shap_values(X[EXPL_FEATS], check_additivity=False))
    except Exception:  # SHAP unavailable → app still works without the explanation
        return None
    df = pd.DataFrame({"feature": EXPL_FEATS, "impact": sv})
    df["factor"] = [f"{pretty_feature(f)} = {value_text(f, out['filled'])}".rstrip(" =") for f in df["feature"]]
    return df.reindex(df["impact"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def run_assessment(values: dict) -> dict:
    out = core.prepare_input(values, PREP)
    probs = {}
    X_agent = out["X_scaled"][AGENT_FEATS]              # only the columns the agents were trained on
    for name, model in ART["agents"].items():
        probs[name] = float(model.predict_proba(X_agent)[0, list(model.classes_).index(POS)])
    w = SUP["weights"]
    fused = float(sum(w[n] * probs[n] for n in probs))
    out["imputed"] = [c for c in out["imputed"] if c in USED_BASE]     # only report fields the model actually uses
    return {"prep": out, "probs": probs, "fused": fused, "weights": w,
            "explanation": explain(out), "snapshot": dict(values)}


def out_of_range(values: dict) -> list[str]:
    msgs = []
    for col, v in values.items():
        sp = SCHEMA.get(col)
        if v is None or sp is None or sp["type"] != "numeric":
            continue
        if v < sp["min"] or v > sp["max"]:
            unit = FIELD_META.get(col, {}).get("model_unit", "")
            msgs.append(f"**{label_of(col)}** = {fmt_num(v)} {unit} (training data: "
                        f"{fmt_num(sp['min'])}–{fmt_num(sp['max'])})")
    return msgs


# =============================================================================================
# Sidebar
# =============================================================================================
with st.sidebar:
    st.header("🫀 About this tool")
    st.markdown(
        "Three cooperating AI agents estimate cardiovascular (CVD) risk:\n\n"
        "1. **Diagnostic Agent A** – stacking ensemble\n"
        "2. **Diagnostic Agent B** – voting ensemble\n"
        "3. **Supervisory Agent** – weighs both by how *reliable & consistent* each proved during "
        "validation, then issues the final estimate")
    st.divider()
    units = st.radio("Lab units (cholesterol & glucose)", ["mg/dL", "mmol/L"], horizontal=True,
                     help="Choose the unit printed on your lab report. Values are converted automatically.")
    st.divider()
    perf = SUP["summary"].set_index("Agent")
    best = SUP["fused_metrics"].set_index("Experiment").loc[META["deploy_split"]]
    st.caption("**Model card · CAIR-CVD dataset**")
    st.caption(f"Trained on {META.get('dataset_file', '—')} · {META['n_rows']:,} records · "
               f"{META['n_features']} features · deployed agents from the {META['deploy_split']} split "
               f"({META['trained_at']})")
    st.caption(f"Supervisory Agent on held-out data: accuracy {best['accuracy']:.1%}, F1 {best['f1_score']:.1%}, "
               f"ROC-AUC {best['roc_auc']:.2f}")
    if RFE:
        _n_a, _n_all = len(AGENT_FEATS), len(ALL_FEATS)
        if RFE.get("agents_use_rfe", True):
            st.caption(f"Feature selection (RFE): the agents use {_n_a} of {_n_all} features")
        else:
            st.caption(f"Feature selection (RFE): the agents use all {_n_all} features; RFE is applied to "
                       "cross-validation and SHAP only")
    _kf = SUP.get("kfold")
    if _kf:
        _m, _sd = _kf["mean"]["f1_score"], _kf["std"]["f1_score"]
        _txt = " · ".join(f"{a.replace(' Ensemble Agent', '')} {_m[a]:.1%} ± {_sd[a]:.1%}" for a in _m.index)
        st.caption(f"{_kf['n_splits']}-fold cross-validated F1: {_txt}")
    cur = {"scikit-learn": None}
    try:
        import sklearn
        cur["scikit-learn"] = sklearn.__version__
    except Exception:
        pass
    trained_v = META.get("versions", {}).get("scikit-learn")
    if trained_v and cur["scikit-learn"] and trained_v != cur["scikit-learn"]:
        st.warning(f"Model trained with scikit-learn {trained_v}, running {cur['scikit-learn']}. "
                   "Results may be unreliable — use the pinned requirements.txt.")
    st.divider()
    st.warning("**Research prototype — not a medical device.** This is not a diagnosis. "
               "Please consult a qualified clinician about your heart health.", icon="⚠️")


# =============================================================================================
# Main
# =============================================================================================
tab_assess, tab_model = st.tabs(["🩺 Assessment", "🧠 How it works & model performance"])

# ---------------------------------------------------------------------------------------------
with tab_assess:
    b1, b2, _ = st.columns([1.5, 0.7, 3.5])
    b1.button("✨ Fill example values", on_click=fill_example, args=(units,), width="stretch")
    b2.button("Clear", on_click=clear_form, args=(units,), width="stretch")

    values: dict = {}
    remaining = list(INPUT_COLS)
    groups = FORM_GROUPS + [("🗂️ Other information", [c for c in INPUT_COLS if all(c not in g[1] for g in FORM_GROUPS)])]
    for title, cols in groups:
        cols = [c for c in cols if c in remaining]
        if not cols:
            continue
        with st.container(border=True):
            st.markdown(f"**{title}**")
            for i in range(0, len(cols), 4):          # wrap so a busy group stays readable
                row = cols[i:i + 4]
                for slot, col in zip(st.columns(len(row)), row):
                    with slot:
                        values[col] = render_field(col, units)
                    remaining.remove(col)

    calc = [label_of(c) for c in PREP["derived"] if c in USED_BASE]
    if calc:
        st.caption(f"Calculated for you automatically: {', '.join(calc)}. "
                   "Optional fields left blank are estimated from similar patients (KNN), "
                   "exactly as in model training.")
    _not_asked = list(dict.fromkeys(label_of(base_col(f)) for f in UNUSED_FEATS
                                    if base_col(f) not in INPUT_COLS and base_col(f) not in USED_BASE))
    if _not_asked:      # (a removed feature that is still needed to calculate another one stays in the form)
        st.caption("🔎 **Feature selection (RFE):** the model does not use "
                   + ", ".join(_not_asked)
                   + ", so you are not asked for " + ("it." if len(_not_asked) == 1 else "them."))

    if st.button("🔍 Run agentic assessment", type="primary", width="stretch"):
        missing = [label_of(c) for c, v in values.items()
                   if v is None and (SCHEMA[c]["type"] == "categorical" or c in REQUIRED_NUMERIC)]
        sbp, dbp = values.get("col_systolic_bp"), values.get("col_diastolic_bp")
        if missing:
            st.error("Please complete: " + ", ".join(missing))
        elif sbp is not None and dbp is not None and sbp <= dbp:
            st.error("Systolic blood pressure should be higher than diastolic. Please check the two values.")
        else:
            with st.spinner("Diagnostic agents are analysing…"):
                st.session_state[RESULT_KEY] = run_assessment(values)

    res = st.session_state.get(RESULT_KEY)
    if res is not None:
        if res["snapshot"] != values:
            st.info("Inputs changed since this assessment — press **Run agentic assessment** to update.")
        st.divider()
        fused, probs, w, prep_out = res["fused"], res["probs"], res["weights"], res["prep"]
        color, band = ((GREEN, "Lower estimated risk") if fused < BAND_LOW else
                       (RED, "Higher estimated risk") if fused > BAND_HIGH else
                       (AMBER, "Borderline — close to the decision boundary"))
        verdict = "high-risk" if fused >= 0.5 else "low-risk"

        ood = out_of_range(res["snapshot"])
        if ood:
            st.warning("Some values fall outside the range the model was trained on, so the estimate may be "
                       "less reliable:\n\n" + "\n".join(f"- {m}" for m in ood))

        left, right = st.columns([1, 1.25], gap="large")
        with left:
            st.markdown(f"""
<div class="hd-card">
  <div class="hd-kicker">Supervisory Agent · final estimate</div>
  <div class="hd-big" style="color:{color}">{fused:.0%}</div>
  <div class="hd-label" style="color:{color}">{band}</div>
  <div class="hd-track"><div class="hd-marker" style="left:{fused * 100:.1f}%"></div></div>
  <div class="hd-scale"><span>0%</span><span>50%</span><span>100%</span></div>
  <div class="hd-note">Model-estimated probability that this profile belongs to the <b>high-risk group</b>
  in the training data. Classification: <b>{verdict} class</b>.</div>
</div>""", unsafe_allow_html=True)
        with right:
            pa, pb = probs[AGENT_A], probs[AGENT_B]
            agree = (pa >= 0.5) == (pb >= 0.5)
            c1, c2 = st.columns(2)
            with c1, st.container(border=True):
                st.markdown("**🧩 Diagnostic Agent A**")
                st.caption("Stacking: RF + Gradient Boosting + neural net")
                st.metric("Estimated risk", f"{pa:.0%}", "high-risk class" if pa >= .5 else "low-risk class",
                          delta_color="off")
            with c2, st.container(border=True):
                st.markdown("**🗳️ Diagnostic Agent B**")
                st.caption("Soft voting: CatBoost + RF + XGBoost + SVM + LR")
                st.metric("Estimated risk", f"{pb:.0%}", "high-risk class" if pb >= .5 else "low-risk class",
                          delta_color="off")
            with st.container(border=True):
                st.markdown("**🧠 Supervisory Agent**")
                if agree:
                    msg = (f"Both diagnostic agents independently reached the **same conclusion** "
                           f"({verdict} class). Combining them with reliability weights "
                           f"(A {w[AGENT_A]:.0%} · B {w[AGENT_B]:.0%}) gives **{fused:.0%}**.")
                else:
                    lead = AGENT_A if w[AGENT_A] >= w[AGENT_B] else AGENT_B
                    msg = (f"The diagnostic agents **disagree** (A: {pa:.0%}, B: {pb:.0%}). "
                           f"The Supervisory Agent resolved the conflict by weighting each agent by its validated "
                           f"reliability (A {w[AGENT_A]:.0%} · B {w[AGENT_B]:.0%}), giving slightly more say to the "
                           f"{lead.replace(' Agent', '').lower()} agent → **{fused:.0%}**.")
                if abs(pa - pb) > AGENT_DISAGREE_GAP:
                    msg += " The agents' estimates differ noticeably, so treat this result with extra caution."
                st.markdown(msg)

        # ---- why?
        st.subheader("Why this result?")
        exp = res["explanation"]
        if exp is not None:
            top = exp.head(8).copy()
            top["direction"] = np.where(top["impact"] > 0, "raises risk", "lowers risk")
            chart = (alt.Chart(top).mark_bar(cornerRadiusEnd=3)
                     .encode(x=alt.X("impact:Q", title="← lowers estimated risk        raises estimated risk →"),
                             y=alt.Y("factor:N", sort=list(top["factor"]), title=None,
                                     axis=alt.Axis(labelLimit=320)),
                             color=alt.Color("direction:N", legend=None,
                                             scale=alt.Scale(domain=["raises risk", "lowers risk"], range=[RED, GREEN])),
                             tooltip=["factor", "direction", alt.Tooltip("impact:Q", format="+.3f")])
                     .properties(height=32 * len(top) + 30))
            st.altair_chart(chart, width="stretch")
            ups = [f.split(" = ")[0] for f in top[top.impact > 0]["factor"].head(3)]
            downs = [f.split(" = ")[0] for f in top[top.impact < 0]["factor"].head(3)]
            bits = []
            if ups:
                bits.append("pushing the estimate **up**: " + ", ".join(ups))
            if downs:
                bits.append("pulling it **down**: " + ", ".join(downs))
            st.markdown("Main factors " + "; ".join(bits) + ".")
            if EXPLAINER.get("kind") == "kernel":
                st.caption(f"Kernel SHAP explanation of the **{EXPLAINER['agent_name']}** (the more reliable diagnostic agent), "
                           f"on the {len(EXPL_FEATS)} features RFE selected, as in the notebook's interpretation step. "
                           "It explains that agent's own estimate, not the fused score.")
            else:
                st.caption(f"SHAP values from a standalone {EXPLAINER['name'].replace('_', ' ')} model trained on the "
                           f"{len(EXPL_FEATS)} features RFE selected. A guide to what drives the estimate, "
                           "not an exact breakdown of the fused score.")
        else:
            st.info("Feature explanation is unavailable in this environment (SHAP not installed).")

        with st.expander("See the values the model actually used"):
            unavailable = core.UNAVAILABLE_AT_INFERENCE
            rows = []
            for c in PREP["knn_cols"]:
                if c in unavailable or c not in USED_BASE:      # fields RFE removed are not shown
                    continue
                src = ("Calculated" if c in prep_out["derived"] else
                       "Estimated from similar patients" if c in prep_out["imputed"] else "You entered")
                v = prep_out["filled"][c].iloc[0]
                rows.append({"Field": label_of(c),
                             "Value": display_value(c, v) if isinstance(v, str) else f"{fmt_num(float(v))} {FIELD_META.get(c, {}).get('model_unit', '')}".strip(),
                             "Source": src})
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

# ---------------------------------------------------------------------------------------------
with tab_model:
    kf = SUP.get("kfold")
    k = kf["n_splits"] if kf else META.get("kfold_splits", 5)
    _n_sp = SUP.get("n_splits_used", 3)
    _n_kf = SUP.get("n_kfold_rows_used", SUP.get("n_folds_used", 0))      # older files used n_folds_used
    _src = SUP.get("reliability_source", "splits-and-folds" if _n_kf else "splits")
    if _src == "splits-and-kfold-mean":
        rel_basis = f"the {_n_sp} train/test splits and the {k}-fold cross-validation mean ({_n_sp + 1} evaluations per agent)"
        _kf_feeds = " Their mean also feeds the reliability scores below."
    elif _n_kf:
        rel_basis = (f"the {_n_sp} train/test splits and the {_n_kf} cross-validation folds "
                     f"({_n_sp + _n_kf} evaluations per agent)")
        _kf_feeds = " These per-fold results also feed the reliability scores below."
    else:
        rel_basis, _kf_feeds = f"the {_n_sp} train/test splits", ""
    st.subheader("The agentic pipeline")
    st.markdown(
        "- **Data preparation** – column standardisation, duplicate & impossible-value removal, cross-filling of "
        "derived features, KNN imputation, categorical encoding and feature scaling.\n"
        "- **Feature selection (RFE)** – Recursive Feature Elimination with cross-validation removes the least "
        "useful features, so the model only needs the inputs that matter.\n"
        "- **Diagnostic Agent A (stacking)** – Random Forest, Gradient Boosting and a small neural network feed "
        "their probabilities to a logistic-regression meta-learner.\n"
        "- **Diagnostic Agent B (voting)** – CatBoost, Random Forest, XGBoost, an SVM and Logistic Regression each "
        "estimate the risk and their probabilities are averaged (soft voting).\n"
        f"- **Supervisory Agent** – validates both agents with **{k}-fold stratified cross-validation**, then scores each "
        f"agent's *reliability* = mean F1 ÷ (1 + std of F1 across {rel_basis}), so an agent must be both "
        "accurate **and** consistent. The final estimate is the reliability-weighted average of the two agents' "
        "probabilities.\n"
        "- **Interpretation** – Kernel SHAP shows which factors drive the estimate of the most reliable agent.")

    # ---- RFE feature selection
    if RFE:
        sel, ag = RFE["selection"], RFE.get("agents")
        primary = ag if ag else sel
        st.subheader("Feature selection · Recursive Feature Elimination (RFE)")
        agents_rfe = RFE.get("agents_use_rfe", True)
        st.markdown(
            f"RFE with 5-fold cross-validation (**RFECV**) repeatedly trains a **{RFE['selector'].replace('_', ' ')}** "
            + ("model (the candidate with the best F1 on held-out data), " if RFE.get("selector_requested") == "auto"
               else "model, ")
            + "removes the least important feature, and keeps the number of features that gives the best "
            "cross-validated accuracy.\n\n"
            + (f"- The two **diagnostic agents** were trained on the **{len(AGENT_FEATS)} of {len(ALL_FEATS)}** features "
               f"RFECV kept on the {ag['fit_on'] if ag and ag.get('fit_on') else 'training data'} "
               "(the same selection is applied to every split).\n"
               if agents_rfe else
               f"- In this model the **diagnostic agents were trained on all {len(ALL_FEATS)} features**; RFE was applied "
               "to the cross-validation and the SHAP explanation only.\n")
            + f"- **Cross-validation** and the **SHAP explanation** use the **{len(sel['selected'])}** features RFECV kept "
            "on a separate 85/15 split of the data.")
        _cmp = RFE.get("selector_comparison")
        if _cmp is not None:
            with st.expander("How the RFE selector model was chosen"):
                _t = _cmp.copy()
                _t["Role"] = ["✅ drives RFE" if m == RFE["selector"] else
                              ("can be compared, cannot drive RFE" if m == "svm" else "") for m in _t["model"]]
                _t["model"] = _t["model"].str.replace("_", " ").str.title()
                _t = _t.rename(columns={"model": "Candidate model", "accuracy": "Accuracy", "f1_score": "F1-score"})
                st.dataframe(_t.style.format({"Accuracy": "{:.3f}", "F1-score": "{:.3f}"}), hide_index=True, width="stretch")
                st.caption("Each candidate was trained on the selection split and scored on its held-out part. RFE needs "
                           "feature importances, so the RBF-kernel SVM is compared but never used as the selector."
                           + ("" if RFE.get("selector_requested") == "auto" else
                              " This model was trained with the selector forced to Gradient Boosting."))
        if ag and ag.get("split_f1") is not None:
            with st.expander("Which split the agents' RFECV was fitted on"):
                _sf = ag["split_f1"].copy()
                _sf["Used for RFECV"] = ["✅ best F1" if str(sp) == str(ag["fit_on"]).split(" ")[0] else "" for sp in _sf["Split"]]
                st.dataframe(_sf.style.format({"Accuracy": "{:.3f}", "F1-Score": "{:.3f}"}), hide_index=True, width="stretch")
                st.caption(f"The {RFE['selector'].replace('_', ' ')} model was trained on every train/test split (all features) "
                           "and scored on its test part. RFECV was then fitted on the training data of the split with the "
                           "best F1, and that feature selection was applied to all three splits.")
        m1, m2, m3 = st.columns(3)
        m1.metric("Features available", len(ALL_FEATS))
        m2.metric("Used by the diagnostic agents", len(AGENT_FEATS))
        m3.metric("Removed for the agents", len(ALL_FEATS) - len(AGENT_FEATS))

        kf_feats = set(RFE.get("kfold_features", ALL_FEATS))
        tick = lambda ok: "✅" if ok else "—"          # noqa: E731
        feat_rows = [{"Feature": pretty_feature(f),
                      "Diagnostic agents": tick(f in AGENT_FEATS),
                      "Cross-validation": tick(f in kf_feats),
                      "SHAP explanation": tick(f in EXPL_FEATS),
                      "RFE rank (1 = kept)": primary["ranking"].get(f, 1)} for f in ALL_FEATS]
        feat_df = (pd.DataFrame(feat_rows).sort_values(["RFE rank (1 = kept)", "Feature"], ascending=[False, True])
                   .reset_index(drop=True))                       # removed features first: they are the news
        st.dataframe(feat_df, hide_index=True, width="stretch", height=(len(feat_df) + 1) * 35 + 3)
        st.caption("RFE rank: 1 = kept; a higher number means the feature was eliminated earlier "
                   f"(from the RFECV on the {'agents' if ag else 'selection'} data).")
        curve = primary.get("curve")
        if curve is not None and len(curve):
            best_n = primary["n_features"]
            base = alt.Chart(curve).encode(x=alt.X("n_features:Q", title="Number of features kept",
                                                   axis=alt.Axis(tickMinStep=1)))
            band = base.mark_area(opacity=0.18, color="#d6336c").encode(
                y=alt.Y("lo:Q", title="Cross-validated accuracy", scale=alt.Scale(zero=False)), y2="hi:Q"
            ).transform_calculate(lo="datum.mean_accuracy - datum.std_accuracy", hi="datum.mean_accuracy + datum.std_accuracy")
            line = base.mark_line(color="#d6336c", point=True).encode(
                y="mean_accuracy:Q", tooltip=[alt.Tooltip("n_features:Q", title="Features"),
                                              alt.Tooltip("mean_accuracy:Q", title="CV accuracy", format=".3f")])
            rule = alt.Chart(pd.DataFrame({"n": [best_n]})).mark_rule(strokeDash=[5, 4], color="#444").encode(x="n:Q")
            st.altair_chart((band + line + rule).properties(height=260), width="stretch")
            st.caption(f"Cross-validated accuracy for each number of features (band = ±1 std across the 5 folds). "
                       f"The dashed line marks the {best_n} features RFECV chose.")

    # ---- k-fold cross-validation
    if kf:
        st.subheader(f"{k}-fold cross-validation · how well does it generalise?")
        st.caption(f"Each agent was trained and scored {k} times, every time holding out a different 1/{k} of the "
                   "data (class ratio preserved in every fold). Values are mean ± standard deviation across folds; "
                   "a small ± means the agent performs consistently regardless of which patients it is tested on."
                   + (f" Cross-validation used the {kf['n_features']} RFE-selected features." if kf.get("n_features") else "")
                   + _kf_feeds)
        mean_df, std_df = kf["mean"], kf["std"]
        view = pd.DataFrame({m: [f"{mean_df.loc[a, m]:.3f} ± {std_df.loc[a, m]:.3f}" for a in mean_df.index]
                             for m in mean_df.columns}, index=mean_df.index)
        view.index.name = "Agent"
        view.columns = [c.replace("_", " ").title().replace("Roc Auc", "ROC-AUC") for c in view.columns]
        st.dataframe(view.reset_index(), hide_index=True, width="stretch")
        folds = kf["folds"].copy()
        chart = (alt.Chart(folds).mark_line(point=alt.OverlayMarkDef(size=70), strokeWidth=2)
                 .encode(x=alt.X("Fold:O", title="Fold", axis=alt.Axis(labelAngle=0)),
                         y=alt.Y("f1_score:Q", title="F1-score", scale=alt.Scale(zero=False)),
                         color=alt.Color("Agent:N", legend=alt.Legend(orient="bottom", title=None)),
                         tooltip=["Agent", "Fold", alt.Tooltip("f1_score:Q", format=".3f"),
                                  alt.Tooltip("accuracy:Q", format=".3f"), alt.Tooltip("roc_auc:Q", format=".3f")])
                 .properties(height=240))
        st.altair_chart(chart, width="stretch")
        with st.expander("Per-fold results"):
            pf = folds.copy()
            st.dataframe(pf.style.format({c: "{:.3f}" for c in pf.columns if c not in ("Fold", "Agent")}),
                         hide_index=True, width="stretch")

    st.subheader("Supervisory Agent · reliability assessment")
    s_ = SUP["summary"].copy()
    st.dataframe(s_.style.format({c: "{:.3f}" for c in s_.columns if c != "Agent"}), hide_index=True,
                 width="stretch")
    st.caption(f"Reliability and the fusion weights below are computed from {rel_basis}. "
               "Fusion weights: " + " · ".join(f"{k_} {v:.1%}" for k_, v in SUP["weights"].items()))

    st.markdown("**Diagnostic agents on each held-out test split**")
    p = ART["performance"].copy()
    st.dataframe(p.style.format({c: "{:.3f}" for c in p.columns if c not in ("Experiment", "Agent")}),
                 hide_index=True, width="stretch")
    st.markdown("**Fused (Supervisory) decision on each split** — incl. how often the two agents agreed")
    f = SUP["fused_metrics"].copy()
    st.dataframe(f.style.format({c: "{:.3f}" for c in f.columns if c != "Experiment"}),
                 hide_index=True, width="stretch")

    _fk = SUP.get("fused_kfold")
    if _fk and _fk.get("n_folds"):
        st.markdown(f"**Fused (Supervisory) decision across the {_fk['n_folds']} cross-validation folds** — mean ± std")
        _fkt = pd.DataFrame([{c.replace("_", " ").title(): f"{_fk['mean'][c]:.3f} ± {_fk['std'][c]:.3f}"
                              for c in ("accuracy", "precision", "recall", "f1_score", "agent_agreement")}])
        st.dataframe(_fkt, hide_index=True, width="stretch")

    gi = ART["explainer"].get("global_importance")
    if gi is not None:
        st.subheader("Global feature importance (SHAP)" + (f" · {EXPLAINER['agent_name']}" if EXPLAINER.get("kind") == "kernel" else ""))
        g = gi.head(12).copy()
        g["feature"] = g["feature"].map(pretty_feature)
        st.altair_chart(alt.Chart(g).mark_bar(cornerRadiusEnd=3, color="#d6336c")
                        .encode(x=alt.X("mean_abs_shap:Q", title="Mean |SHAP value|"),
                                y=alt.Y("feature:N", sort="-x", title=None,
                                        axis=alt.Axis(labelLimit=320)))
                        .properties(height=30 * len(g) + 30), width="stretch")

    with st.expander("Limitations — please read"):
        st.markdown(
            f"- Trained on **{META['n_rows']:,} records** from a single dataset (`{META['dataset_file']}`); no external "
            "or prospective validation. Performance on other populations may differ.\n"
            "- Data cleaning and missing-value imputation were fitted on the whole dataset before it was split, so "
            "the cross-validation and test scores can be slightly optimistic.\n"
            "- Feature selection (RFE) was fitted on training data of one split and then applied to the others, "
            "so held-out and cross-validation scores can be slightly optimistic.\n"
            "- The output is a *statistical estimate of membership in the dataset's high-risk group*, not a clinical "
            "diagnosis and not a substitute for a medical assessment.\n"
            "- Shown risk bands (lower / borderline / higher) are presentation aids, not clinical thresholds.\n"
            "- Inputs outside the training range, or many blank optional fields, reduce reliability.")
