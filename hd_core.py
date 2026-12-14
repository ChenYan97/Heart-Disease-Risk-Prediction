"""
hd_core.py — shared preprocessing + inference logic
====================================================
Used by BOTH train_and_save.py (training time) and app.py (prediction time), so the
exact same preprocessing is applied when a model is trained and when a user's input is scored.

It is a refactor of Pipelines 1-2 of the notebook
"Agentic AI in Heart Disease Prediction", with two differences:
  * every fitted object (KNN imputer, ordinal encoders, encoding rules, scaler) is *kept*
    so it can be re-applied to a single new patient at prediction time;
  * a few latent bugs in code paths your dataset never triggers were fixed (see README).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

# ---------------------------------------------------------------------------------------------
# Constants (copied from the notebook)
# ---------------------------------------------------------------------------------------------
KEYWORD_RULES = {
    'sex': ['sex', 'gender'],
    'age': ['age'],
    'weight': ['weight', 'weight (kg)'],
    'height': ['height'],
    'height_m': ['height (m)'],
    'height_cm': ['height (cm)'],
    'bmi': ['bmi', 'body mass index'],
    'abd': ['abdominal circumference (cm)', 'waist'],
    'wthr': ['waist-to-height ratio'],
    'smoking': ['smoking status', 'smoke', 'is_smoking'],
    'cigs': ['cigarettes per day', 'cigsPerDay'],
    'diabetes': ['diabetes status', 'diabetes'],
    'alcohol': ['alcohol'],
    'BPMeds': ['blood pressure meds', 'bpmeds'],
    'stroke': ['stroke', 'prevalentStroke'],
    'hyp': ['hypertension', 'prevalentHyp'],
    'edu': ['education'],
    'bp': ['bp', 'blood pressure', 'restingbp', 'blood pressure (mmhg)', 'trestbps'],
    'bpcat': ['blood pressure category', 'bp category'],
    'systolic_bp': ['systolic bp', 'sysbp', 'pressurehight', 'ap_hi'],
    'diastolic_bp': ['diastolic bp', 'diabp', 'pressurelow', 'ap_lo'],
    'chol': ['total cholesterol', 'cholesterol', 'total cholesterol (mg/dl)', 'chol', 'totchol'],
    'hdl': ['hdl', 'hdl (mg/dl)'],
    'ldl': ['ldl', 'estimated ldl', 'estimated ldl (mg/dl)'],
    'fbs': ['fasting blood sugar', 'fasting blood sugar (mg/dl)', 'fbs', 'glucose', 'gluc', 'fastingbs'],
    'phy_act': ['physical activity level', 'physical activity', 'active'],
    'family_hist': ['Family History of CVD', 'family history'],
    'heartrate': ['heart rate', 'heartrate', 'thalch', 'MaxHR', 'impulse'],
    'chest_pain': ['chestpaintype', 'chest pain', 'cp'],
    'ecg': ['ecg', 'ecg results', 'restingecg'],
    'exang': ['exang', 'ExerciseAngina'],
    'oldpeak': ['oldpeak'],
    'slope': ['slope', 'slope of peak exercise ST segment', 'ST Slope'],
    'thal': ['thal', 'thallium stress test result'],
    'ca': ['ca', 'number of major vessels (0-3)'],
    'kcm': ['CK-MB (kcm)', 'kcm'],
    'troponin': ['troponin', 'Test-Troponin'],
    'risk_score': ['cvd risk score'],
    'target': ['cvd risk level', 'TenYearCHD', 'class', 'cardio', 'num', 'HeartDisease'],
}

# Clinically plausible ranges (Cleveland Clinic, Guinness World Records, NLM) — notebook Step 4.
PLAUSIBLE_RANGES = {
    'col_age': (0, 130), 'col_weight': (2, 635), 'col_height_m': (0.3, 2.8),
    'col_height_cm': (30, 280), 'col_bmi': (6, 200), 'col_abd': (30, 305),
    'col_systolic_bp': (0, 370), 'col_diastolic_bp': (0, 360), 'col_chol': (50, 1000),
    'col_hdl': (0, 150), 'col_ldl': (0, 600), 'col_fbs': (0, 2700),
    'col_wthr': (0.2, 2.0), 'col_risk_score': (0, 100),
}

# Columns the model saw in training but that a user cannot supply at prediction time
# (the notebook drops the risk score before modelling because it leaks the target).
UNAVAILABLE_AT_INFERENCE = {'col_risk_score'}

DERIVABLE = ('col_bmi', 'col_wthr', 'col_bpcat')

_MAPS = {
    'yes_no': {'yes': 1, 'y': 1, 'no': 0, 'n': 0},
    'low_inter_high': {'low': 0, 'intermediary': 1, 'high': 2},
    'bp_category': {'normal': 0, 'elevated': 1, 'hypertension stage 1': 2, 'hypertension stage 2': 3},
    'low_mod_high': {'low': 0, 'moderate': 1, 'high': 2},
    'low_high': {'low': 0, 'high': 1},
}


def is_categorical(s: pd.Series) -> bool:
    """True for text columns. Robust to both pandas 2.x (object) and 3.x (str) dtypes."""
    return not pd.api.types.is_numeric_dtype(s)


# ---------------------------------------------------------------------------------------------
# Pipeline 2, Steps 1-7 (cleaning) — logic identical to the notebook
# ---------------------------------------------------------------------------------------------
def standardize_dataset_columns(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    def clean_str(text):
        return re.sub(r'[^a-z0-9]', '', str(text).lower())

    keyword_lookup = {}
    for target_key, keywords in KEYWORD_RULES.items():
        for kw in keywords:
            keyword_lookup[clean_str(kw)] = f"col_{target_key}"

    new_names = []
    for original in df.columns:
        norm = clean_str(original)
        if norm in keyword_lookup:
            new_names.append(keyword_lookup[norm])
        else:
            s = re.sub(r'[^a-zA-Z0-9]', '_', original).strip('_')
            s = re.sub(r'_+', '_', s).lower()
            new_names.append(f"col_{s}")

    seen, unique = {}, []
    for name in new_names:
        if name in seen:
            seen[name] += 1
            unique.append(f"{name}_{seen[name]}")
        else:
            seen[name] = 0
            unique.append(name)

    out = df.copy()
    out.columns = unique
    if verbose:
        print("  column mapping:")
        for a, b in zip(df.columns, unique):
            print(f"    {a!r:38s} -> {b}")
    return out


def check_target_column(df: pd.DataFrame, target: str | None = None) -> pd.DataFrame:
    """Non-interactive version of Step 2: the notebook's input() prompt is replaced by --target."""
    if 'col_target' in df.columns:
        return df
    if target:
        cand = [c for c in df.columns if c == target or c == f"col_{target}"]
        if cand:
            return df.rename(columns={cand[0]: 'col_target'})
    raise ValueError(
        "Could not find the target column automatically. Re-run with --target <column name> "
        f"(standardised columns available: {list(df.columns)})")


def deduplicated(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    n = int(df.duplicated().sum())
    if verbose:
        print(f"  removed {n} duplicate records" if n else "  no duplicate records")
    return df.drop_duplicates().reset_index(drop=True)


def unreasonable_values(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    df = df.copy()
    # Height unit standardisation (fixed: the notebook called .max/.median without parentheses
    # and never assigned the result of .drop(); only triggers for a generic 'Height' column).
    if 'col_height' in df.columns:
        h = pd.to_numeric(df['col_height'], errors='coerce')
        if h.max() < 3.0 and h.median() < 3.0:
            df['col_height_m'] = h
            df = df.drop(columns=['col_height'])
        elif h.min() > 30 and h.median() > 30:
            df['col_height_m'] = h * 0.01
            df = df.drop(columns=['col_height'])

    total = 0
    for col, (low, high) in PLAUSIBLE_RANGES.items():
        if col not in df.columns:
            continue
        num = pd.to_numeric(df[col], errors='coerce')
        bad = (num < low) | (num > high) | (num.isna() & df[col].notna())
        total += int(bad.sum())
        df[col] = num
        df.loc[bad, col] = np.nan
        if verbose and bad.sum():
            print(f"  {col:20s}: {int(bad.sum())} out-of-range values -> NaN")
    if verbose and total == 0:
        print("  no unreasonable values")
    return df


def cross_filling_dup(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    df = df.copy()
    if 'col_bp' in df.columns and is_categorical(df['col_bp']):
        if df['col_bp'].astype(str).str.contains('/').any():
            parts = df['col_bp'].astype(str).str.split('/', expand=True)
            df['col_sys_bp'] = pd.to_numeric(parts[0], errors='coerce')
            df['col_dia_bp'] = pd.to_numeric(parts[1], errors='coerce')
            df = df.drop(columns=['col_bp'])

    numeric = df.select_dtypes(include=np.number)
    corr = numeric.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    pairs = []
    for col in upper.columns:
        for orig, val in upper[col][upper[col] >= 0.995].items():
            pairs.append((orig, col, val))

    for a, b, _ in pairs:
        both = df[a].notna() & df[b].notna()
        if not both.any():
            continue
        ratio = (df.loc[both, a] / df.loc[both, b]).median()
        fill_a = df[a].isna() & df[b].notna()
        df.loc[fill_a, a] = df.loc[fill_a, b] * ratio
        fill_b = df[b].isna() & df[a].notna()
        if ratio != 0:
            df.loc[fill_b, b] = df.loc[fill_b, a] / ratio
    if verbose:
        print("  duplicate pairs cross-filled: " + (", ".join(f"{a}~{b}" for a, b, _ in pairs) or "none"))
    return df


def cross_filling_calc(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    df = df.copy()
    has_bmi = {'col_bmi', 'col_height_m', 'col_weight'} <= set(df.columns)
    has_whr = {'col_wthr', 'col_height_m', 'col_abd'} <= set(df.columns)
    if has_bmi:
        m = df['col_bmi'].isnull() & df['col_weight'].notnull() & df['col_height_m'].notnull()
        df.loc[m, 'col_bmi'] = df.loc[m, 'col_weight'] / (df.loc[m, 'col_height_m'] ** 2)
        m = df['col_weight'].isnull() & df['col_bmi'].notnull() & df['col_height_m'].notnull()
        df.loc[m, 'col_weight'] = df.loc[m, 'col_bmi'] * (df.loc[m, 'col_height_m'] ** 2)
        m = df['col_height_m'].isnull() & df['col_bmi'].notnull() & df['col_weight'].notnull()
        # fixed: notebook wrote `** 1/2` (= /2) instead of the square root
        df.loc[m, 'col_height_m'] = (df.loc[m, 'col_weight'] / df.loc[m, 'col_bmi']) ** 0.5
    if has_whr:
        m = df['col_wthr'].isnull() & df['col_abd'].notnull() & df['col_height_m'].notnull()
        df.loc[m, 'col_wthr'] = df.loc[m, 'col_abd'] / (df.loc[m, 'col_height_m'] * 100)
        m = df['col_abd'].isnull() & df['col_wthr'].notnull() & df['col_height_m'].notnull()
        df.loc[m, 'col_abd'] = df.loc[m, 'col_wthr'] * (df.loc[m, 'col_height_m'] * 100)
        m = df['col_height_m'].isnull() & df['col_abd'].notnull() & df['col_wthr'].notnull()
        df.loc[m, 'col_height_m'] = (df.loc[m, 'col_abd'] / df.loc[m, 'col_wthr']) / 100
    if verbose:
        print("  calculation features cross-filled" if (has_bmi or has_whr) else "  no calculation features")
    return df


def remove_dup_features(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    numeric = df.select_dtypes(include=np.number)
    corr = numeric.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    redundant = [c for c in upper.columns if any(upper[c] > 0.995) and c != 'col_target']
    if verbose:
        print(f"  redundant features removed: {redundant or 'none'}")
    return df.drop(columns=redundant) if redundant else df


# ---------------------------------------------------------------------------------------------
# Step 8: KNN imputation — now returns the fitted imputer/encoders so they can be re-used
# ---------------------------------------------------------------------------------------------
def knn_imputation(df: pd.DataFrame, n_neighbors: int = 3):
    cat_cols = [c for c in df.columns if c != 'col_target' and is_categorical(df[c])]
    feature_cols = [c for c in df.columns if c != 'col_target']
    encoders = {}
    knn_in = df[feature_cols].copy()

    for c in cat_cols:
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        ok = df[c].notna()
        codes = pd.Series(np.nan, index=df.index, dtype=float)
        codes.loc[ok] = enc.fit_transform(df.loc[ok, [c]].astype(str)).ravel()
        knn_in[c] = codes
        encoders[c] = enc

    imputer = KNNImputer(n_neighbors=n_neighbors)
    arr = imputer.fit_transform(knn_in[feature_cols])
    out = pd.DataFrame(arr, columns=feature_cols, index=df.index)
    for c in cat_cols:
        out[c] = _decode_ordinal(out[c], encoders[c])
    out['col_target'] = df['col_target'].values

    state = {"knn_cols": feature_cols, "cat_cols": cat_cols, "encoders": encoders, "imputer": imputer}
    return out, state


def _decode_ordinal(codes: pd.Series, enc: OrdinalEncoder) -> np.ndarray:
    n_cat = len(enc.categories_[0])
    idx = codes.round().astype(int).clip(lower=0, upper=n_cat - 1)
    return enc.inverse_transform(idx.to_numpy().reshape(-1, 1)).ravel()


# ---------------------------------------------------------------------------------------------
# Step 9: categorical encoding, split in "fit rules" + "apply rules" so it can be re-used
# ---------------------------------------------------------------------------------------------
def fit_encoding_spec(df: pd.DataFrame, cat_cols: list[str]) -> dict:
    spec = {}
    for col in cat_cols:
        vals = set(df[col].astype(str).str.lower().dropna().unique())
        if vals and vals <= {'yes', 'no', 'y', 'n'}:
            spec[col] = {"kind": "map", "mapping": _MAPS['yes_no']}
        elif vals <= {'low', 'intermediary', 'high'} and 'intermediary' in vals:
            spec[col] = {"kind": "map", "mapping": _MAPS['low_inter_high']}
        elif vals and vals <= set(_MAPS['bp_category']):
            spec[col] = {"kind": "map", "mapping": _MAPS['bp_category']}
        elif vals <= {'low', 'moderate', 'high'} and 'moderate' in vals:
            spec[col] = {"kind": "map", "mapping": _MAPS['low_mod_high']}
        elif vals == {'low', 'high'}:
            spec[col] = {"kind": "map", "mapping": _MAPS['low_high']}
        else:  # one-hot with drop_first=True, exactly like pd.get_dummies in the notebook
            spec[col] = {"kind": "ohe", "categories": sorted(vals)}
    return spec


def apply_encoding(df: pd.DataFrame, spec: dict) -> pd.DataFrame:
    out = df.copy()
    ohe_cols = []
    for col, rule in spec.items():
        if col not in out.columns:
            continue
        if rule["kind"] == "map":
            out[col] = out[col].astype(str).str.lower().map(rule["mapping"])
        else:
            ohe_cols.append(col)
    for col in ohe_cols:                      # dummies are appended at the end, like get_dummies
        low = out[col].astype(str).str.lower()
        for cat in spec[col]["categories"][1:]:
            out[f"{col}_{cat}"] = (low == cat).astype(int)
        out = out.drop(columns=[col])
    return out


# ---------------------------------------------------------------------------------------------
# Steps 10-11: distribution check and stratified splits (scaler is now kept)
# ---------------------------------------------------------------------------------------------
def target_dist_check(df: pd.DataFrame) -> bool:
    """True when the class balance is worse than +/-10% of a perfectly even split (26Nov notebook rule).
    N is the number of classes. (The notebook computes N with `nunique()` on the class *proportions*,
    which is identical except when classes are exactly balanced, where it would wrongly flag imbalance.)"""
    t = df['col_target'].value_counts(normalize=True)
    n_classes = len(t)
    return bool((t.max() > 1 / n_classes * 1.1) or (t.min() < 1 / n_classes * 0.9))


def data_partitioning(df: pd.DataFrame, seed: int, class_imbalance: bool, verbose: bool = True):
    df = df.drop(columns=['col_risk_score'], errors='ignore')   # prevent target leakage
    X_full, y_full = df.drop(columns=['col_target']), df['col_target']
    feature_names = X_full.columns.tolist()
    settings = {"70/30": 0.30, "80/20": 0.20, "85/15": 0.15}
    experiments = {}
    for name, test_size in settings.items():
        X_tr, X_te, y_tr, y_te = train_test_split(
            X_full, y_full, test_size=test_size, stratify=y_full, random_state=seed)
        if class_imbalance:
            from imblearn.over_sampling import SMOTE
            from imblearn.under_sampling import TomekLinks
            X_tr, y_tr = TomekLinks().fit_resample(X_tr, y_tr)
            X_tr, y_tr = SMOTE(random_state=seed).fit_resample(X_tr, y_tr)
        scaler = StandardScaler()
        X_tr_s = pd.DataFrame(scaler.fit_transform(X_tr), columns=feature_names, index=X_tr.index)
        X_te_s = pd.DataFrame(scaler.transform(X_te), columns=feature_names, index=X_te.index)
        # X_*_raw = the same rows BEFORE scaling and feature selection (RFECV is fitted on these, as in the notebook)
        experiments[name] = {"X_train": X_tr_s, "X_test": X_te_s, "y_train": y_tr, "y_test": y_te,
                             "X_train_raw": X_tr, "X_test_raw": X_te, "scaler": scaler}
        if verbose:
            print(f"  split {name}: train={len(X_tr_s)} test={len(X_te_s)} "
                  f"train class balance={np.bincount(y_tr)}")
    return experiments, feature_names


# ---------------------------------------------------------------------------------------------
# Derived inputs (so the user is not asked for things that can be calculated)
# ---------------------------------------------------------------------------------------------
def bp_category_key(systolic: float | None, diastolic: float | None) -> str | None:
    """AHA/ACC blood-pressure categories, as used by the 'Blood Pressure Category' column."""
    if systolic is None or diastolic is None or pd.isna(systolic) or pd.isna(diastolic):
        return None
    if systolic >= 140 or diastolic >= 90:
        return 'hypertension stage 2'
    if systolic >= 130 or diastolic >= 80:
        return 'hypertension stage 1'
    if systolic >= 120:
        return 'elevated'
    return 'normal'


def derive_features(values: dict, prep: dict) -> dict:
    """Return a copy of `values` with BMI / waist-to-height / BP-category filled in."""
    v = dict(values)
    derived = prep.get("derived", [])
    h, w, abd = v.get('col_height_m'), v.get('col_weight'), v.get('col_abd')
    if 'col_bmi' in derived:
        v['col_bmi'] = (w / h ** 2) if (w is not None and h) else None
    if 'col_wthr' in derived:
        v['col_wthr'] = (abd / (h * 100)) if (abd is not None and h) else None
    if 'col_bpcat' in derived:
        key = bp_category_key(v.get('col_systolic_bp'), v.get('col_diastolic_bp'))
        v['col_bpcat'] = prep['bpcat_labels'].get(key) if key else None
    return v


def validate_derivations(df: pd.DataFrame, verbose: bool = True) -> tuple[list[str], dict]:
    """Check on the training data that the app's own BMI / WHR / BP-category formulas reproduce
    the dataset's columns. A derivation that does not match is switched off (user is asked instead)."""
    ok, bpcat_labels = [], {}
    if {'col_bmi', 'col_weight', 'col_height_m'} <= set(df.columns):
        calc = df['col_weight'] / df['col_height_m'] ** 2
        err = ((calc - df['col_bmi']).abs() / df['col_bmi']).median()
        if verbose:
            print(f"  BMI = weight/height^2 : median relative error {err:.2%}")
        if err < 0.03:
            ok.append('col_bmi')
    if {'col_wthr', 'col_abd', 'col_height_m'} <= set(df.columns):
        calc = df['col_abd'] / (df['col_height_m'] * 100)
        err = ((calc - df['col_wthr']).abs() / df['col_wthr']).median()
        if verbose:
            print(f"  WHtR = waist/height   : median relative error {err:.2%}")
        if err < 0.03:
            ok.append('col_wthr')
    if {'col_bpcat', 'col_systolic_bp', 'col_diastolic_bp'} <= set(df.columns):
        keys = [bp_category_key(s, d) for s, d in zip(df['col_systolic_bp'], df['col_diastolic_bp'])]
        actual = df['col_bpcat'].astype(str).str.lower()
        m = pd.Series(keys, index=df.index).notna() & df['col_bpcat'].notna()
        agree = (pd.Series(keys, index=df.index)[m] == actual[m]).mean() if m.any() else 0.0
        if verbose:
            print(f"  BP category rule (AHA) : agrees with dataset on {agree:.1%} of rows")
        labels = {str(x).lower(): x for x in df['col_bpcat'].dropna().unique()}
        if agree >= 0.90 and set(labels) <= set(_MAPS['bp_category']):
            ok.append('col_bpcat')
            bpcat_labels = labels
    return ok, bpcat_labels


# ---------------------------------------------------------------------------------------------
# Inference: one patient -> model-ready row
# ---------------------------------------------------------------------------------------------
def prepare_input(values: dict, prep: dict) -> dict:
    """
    values : {standardised column name -> number / category string / None (unknown)}
    Returns dict with X_scaled (model input), X_final (pre-scaling), filled (after imputation),
    derived (calculated fields) and imputed (columns estimated by KNN).
    """
    v = derive_features(values, prep)
    knn_cols, cat_cols, encoders = prep['knn_cols'], prep['cat_cols'], prep['encoders']

    row, missing = {}, []
    for c in knn_cols:
        val = v.get(c)
        if c in UNAVAILABLE_AT_INFERENCE or val is None or (isinstance(val, float) and np.isnan(val)):
            row[c] = np.nan
            if c not in UNAVAILABLE_AT_INFERENCE:
                missing.append(c)
        elif c in cat_cols:
            row[c] = float(encoders[c].transform(pd.DataFrame({c: [str(val)]}))[0, 0])
        else:
            row[c] = float(val)
    df_row = pd.DataFrame([row], columns=knn_cols)

    arr = prep['imputer'].transform(df_row)
    filled = pd.DataFrame(arr, columns=knn_cols)
    for c in cat_cols:
        filled[c] = _decode_ordinal(filled[c], encoders[c])

    encoded = apply_encoding(filled, prep['encoding_spec'])
    X_final = encoded.reindex(columns=prep['feature_names'], fill_value=0).astype(float)
    X_scaled = pd.DataFrame(prep['scaler'].transform(X_final), columns=prep['feature_names'])

    derived = {c: v[c] for c in prep.get('derived', []) if v.get(c) is not None}
    return {"X_scaled": X_scaled, "X_final": X_final, "filled": filled,
            "derived": derived, "imputed": missing}
