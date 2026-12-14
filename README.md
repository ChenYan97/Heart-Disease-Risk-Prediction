# 🫀 Agentic AI Heart Disease Risk Assessment — Streamlit app (CAIR-CVD dataset)

Enter health data → two **Diagnostic Agents** each estimate the risk → a **Supervisory Agent** weighs them by
validated reliability → **Kernel SHAP** explains what drove the most reliable agent's estimate.

**Feature selection:** Recursive Feature Elimination with cross-validation (RFECV) decides which inputs the model
really needs. The app only asks for those, and shows what RFE kept and removed on the *How it works* tab.

| Agent | Models inside |
|---|---|
| Diagnostic Agent A (stacking) | Random Forest + Gradient Boosting + **neural network (CairTinyNN)** → logistic-regression meta-learner |
| Diagnostic Agent B (soft voting) | CatBoost + Random Forest + XGBoost + SVM + Logistic Regression, probabilities averaged |
| Supervisory Agent | 5-fold stratified cross-validation (on the RFE-selected features); reliability = mean F1 ÷ (1 + std F1 over the 3 splits); reliability-weighted fusion |

| File | Purpose |
|---|---|
| `app.py` | The Streamlit user interface |
| `hd_core.py` | Data preprocessing shared by training and the app (so inputs are processed exactly as in training) |
| `hd_nn.py` | The CairTinyNN neural network (PyTorch for training + a NumPy twin for the app) |
| `train_and_save.py` | Trains everything on your CSV and writes `model_artifacts.joblib` + a pinned `requirements.txt` |
| `requirements.txt` | Template; replace with the pinned one produced by training |
| `.streamlit/config.toml` | Theme |

`model_artifacts.joblib` is **not** included: you create it from your dataset in Step 1.

---

## Step 1 — Train and save the model (once) — Google Colab

1. Open a new Colab notebook. In the left **Files** panel, upload `hd_core.py`, `hd_nn.py`, `train_and_save.py`.
2. Run this cell (adjust the CSV path if yours differs):

```python
!pip -q install catboost shap imbalanced-learn xgboost
from google.colab import drive; drive.mount('/content/drive')

!python train_and_save.py \
    --data "/content/drive/MyDrive/Research Project/Dataset/CAIR_CVD_2025_Dataset.csv" \
    --outdir /content/deploy

from google.colab import files
files.download('/content/deploy/model_artifacts.joblib')
files.download('/content/deploy/requirements.txt')      # pinned library versions
```

It runs the same pipeline as your notebook (preprocessing → model comparison + RFECV → both agents on three splits →
5-fold CV → reliability & fusion → Kernel SHAP) and prints the same tables, so you can compare them with the notebook.
The two RFECV runs (5-fold, one feature removed at a time) and the Kernel SHAP step are the slowest parts, so be patient
and keep the Colab tab open. The last lines of the output tell you **which Python version to use** (Colab: normally 3.12).

### How RFECV and the cross-validation work (as in the notebook)

The script follows the notebook's RFECV logic step by step, and prints every selection:

1. **Which model drives RFE:** six candidates (Random Forest, XGBoost, SVM, CatBoost, Gradient Boosting, Logistic
   Regression) are scored by F1 and the best one wins. The RBF-kernel SVM is compared but can never drive RFE (it has no
   feature importances; your notebook would stop with an error if it ever won), so the best of the other five is used.
   Force a model with `--selector catboost` (etc.).
2. **RFECV for the diagnostic agents:** the selector model is trained on each of the three train/test splits
   (all features, unscaled). RFECV (`step=1`, 5-fold stratified cross-validation, accuracy scoring) is then fitted on the
   training data of the **split with the best F1**, and that feature selection is applied to all three splits. Both
   agents are trained on these features, so the app asks only for the inputs they need.
3. **RFECV for the 5-fold cross-validation:** a separate RFECV on a plain 85/15 split of the whole dataset chooses the
   features for the k-fold experiment; the same selection is applied to every fold, and each fold is scaled
   (and resampled, if the classes were imbalanced) using its training part only.
4. **RFECV for SHAP:** the same RFECV as in 3 (a fresh run on the same split).

The two selections (steps 2 and 3) can differ; the "How it works" tab shows which feature is used where.

**One thing to be aware of:** in steps 2 and 3 the feature selection is made once, on one split, and then applied to
other data that contains some of the same rows. The selection therefore "saw" part of the data later used for testing, so
test and cross-validation scores can be slightly optimistic. If you want the cross-validation to be strictly honest, RFECV
would have to be re-run inside every fold using only that fold's training data (nested selection). That is not what the
notebook does and the app does not do it either.

### How the supervisor and SHAP work (as in the notebook)

- **Reliability and fusion weights** come from the three train/test splits **plus the 5-fold cross-validation mean**
  (4 evaluations per agent): reliability = mean F1 ÷ (1 + std F1). `--reliability splits-and-folds` uses each of the
  5 folds instead (8 evaluations); `--reliability splits` uses the three splits only.
- The fused (supervisory) decision is evaluated on the three splits and across the 5 folds.
- **SHAP explains the most reliable agent** (the one with the higher reliability score), using `KernelExplainer` on its
  `predict_proba`: that agent is refitted on the unscaled RFE-selected features of a plain 85/15 split, and the training
  data is summarised with k-means (50 clusters). Because Kernel SHAP is slow, the script uses 500 samples per explanation
  (and in the app, per patient: about 1–2 seconds) and ranks features over 100 validation rows. The notebook uses SHAP's
  default of ~2,000 samples; pass `--shap-nsamples 0` to match it (slower to train, and each patient takes ~4x longer in
  the app). In my tests the 500-sample explanations were stable.

## Step 2 — Run the app on your own computer

1. Install **Python 3.12** (the same minor version printed at the end of Step 1).
2. Make a folder and put in it: `app.py`, `hd_core.py`, `hd_nn.py`, `model_artifacts.joblib`, the **pinned**
   `requirements.txt` from Step 1, and the `.streamlit` folder.
3. Open a terminal **in that folder** and run:

**Windows (PowerShell)**
```powershell
py -3.12 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
**macOS / Linux**
```bash
python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
4. Your browser opens automatically. If it doesn't, go to **http://localhost:8501**.
   Keep the terminal open while using the app; `Ctrl+C` stops it.

`localhost` only works on the computer that is running Streamlit. It will **not** work if you started the app inside
Google Colab or on a remote server. To share the app with other people, use Step 3.

## Step 3 — Get a public link (Streamlit Community Cloud, free)

1. Create a GitHub repository (private is fine) and upload: `app.py`, `hd_core.py`, `hd_nn.py`,
   `model_artifacts.joblib`, the **pinned** `requirements.txt`, and `.streamlit/config.toml`
   (GitHub's web uploader accepts files up to 25 MB; the model file is normally a few MB).
2. Go to <https://share.streamlit.io>, sign in with GitHub → **Create app** → choose the repo, branch `main`,
   main file `app.py`.
3. **Advanced settings → Python version**: choose the version printed in Step 1.
4. **Deploy.** After a couple of minutes you get a link like `https://<your-app>.streamlit.app`.
   (Free apps sleep when idle and wake with one click.)

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| "model file … was not found" | `model_artifacts.joblib` must be in the same folder as `app.py`. |
| "model file … could not be loaded" / version error | Use the pinned `requirements.txt` from training and the same Python version. |
| "created by an older or different version of `train_and_save.py`" | The `model_artifacts.joblib` is from an older training run. Re-run the latest `train_and_save.py` and replace both generated files. |
| The form no longer asks for something (e.g. Sex) | RFE removed it from the model, so it is not requested. |
| `ModuleNotFoundError: hd_nn` / `hd_core` | Those two files must sit next to `app.py` (and next to `train_and_save.py` for training). |
| Page can't be reached at localhost:8501 | See the note under Step 2: it only works on the machine running the app. |
| Port 8501 already in use | `streamlit run app.py --server.port 8600`, then open `http://localhost:8600`. |
| Training: "PyTorch is required" | Only needed for training (preinstalled in Colab). Locally: `pip install torch`. |

## Notes on how the app relates to your notebook

- **Same preprocessing:** `hd_core.py` is a refactor of Pipeline 2; on test data it produced train/test matrices identical to the notebook's own code.
- **Cross-validation:** the 5-fold mean feeds the supervisor's reliability scores together with the three train/test splits, and the folds are also shown in their own table, chart and fused-decision summary. Cross-validation runs on the RFE-selected features, as in the notebook.
- **Neural network, no PyTorch at run time:** after training, the CairTinyNN inside Agent A is frozen into an equivalent NumPy version (`hd_nn.NumpyCairTinyNN`). The script checks that Agent A's probabilities are unchanged (differences ~1e-8) and aborts if not. The app therefore needs no PyTorch.
- **Seeded network:** the notebook's network is unseeded; the script seeds it with `--seed` (default 42) so retraining is reproducible. Results will differ very slightly from any single notebook run for that reason.
- **SHAP:** it explains the most reliable agent's own estimate (not the fused score), using the agent refitted on unscaled RFE-selected features, as in the notebook.
- **Imbalance rule and SMOTE:** the notebook's rule (flag imbalance beyond ±10% of an even split) and SMOTE oversampling are used. Neither triggers for the CAIR-CVD data.
- BMI, waist-to-height ratio and blood-pressure category are calculated for the user; at training time the script checks these formulas against your dataset's own columns. A removed feature can still appear in the form when another feature is calculated from it (e.g. abdominal circumference for the waist-to-height ratio).
- Because RFE is fitted on training data of one split and reused for the others, held-out and cross-validation scores can be slightly optimistic.
- Blank optional fields are estimated with the same fitted KNN imputer used in training.

## Assumptions to double-check

- **Class `1` = the high-risk group** in `CVD Risk Level`. If your coding is reversed, the displayed probability would be inverted.
- The 35% / 65% colour bands are presentation aids, not clinical thresholds (`BAND_LOW` / `BAND_HIGH` at the top of `app.py`).
- `model_artifacts.joblib` contains a copy of the numeric training matrix (the KNN imputer needs it). Keep the repository private if the data is confidential.

## Changing dropdown wording

The dropdown text comes from the raw values in the CSV (e.g. `Y`/`N`, `M`/`F`). To show friendlier text, edit the
`CATEGORY_DISPLAY` dictionary near the top of `app.py`. It only changes what the user sees, so no retraining is needed.

> ⚠️ Research prototype — not a medical device, not a diagnosis.
