# 🫀 Agentic AI Heart Disease Risk Assessment — Streamlit app (CAIR-CVD dataset)

Enter health data → two **Diagnostic Agents** each estimate the risk → a **Supervisory Agent** weighs them by
validated reliability → **SHAP** explains what drove the result.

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

It runs the same pipeline as your notebook (preprocessing → RFECV → both agents on three splits → 5-fold CV →
reliability & fusion → SHAP) and prints the same tables, so you can compare them with the notebook. The two RFECV runs
(Gradient Boosting, 5-fold, one feature removed at a time) are the slowest part, so be patient and keep the Colab tab
open. The last lines of the output tell you **which Python version to use** (Colab: normally 3.12).

### How RFE is applied

Both diagnostic agents are trained on the **RFE-selected features**, so the app only asks for the inputs those features
need (the form says which ones were removed). The script prints every selection:

- **The RFE selector model is chosen by a corrected best-model loop:** the model with the best F1 on the selection split
  among Random Forest, XGBoost, CatBoost and Gradient Boosting (the RBF-kernel SVM is compared but can never drive RFE,
  because it has no feature importances). RFECV uses `step=1`, 5-fold stratified CV and accuracy scoring.
- The agents' selection is fitted once on the 70/30 training split and applied to every split.
- The 5-fold cross-validation and the SHAP explanation use a separate RFECV on a plain 85/15 split of the data.
  The two selections can differ (e.g. 16 and 15 features); the "How it works" tab shows which feature is used where.

### Two notebook bugs, fixed in the app (and how to fix the notebook)

Both fixes are the **default** in `train_and_save.py`. Apply the same two edits in the notebook so the two agree.

**1. The best-model loop only recorded its last model.** In `feature_selection`, `all_models_metrics[model_name] = metrics`
sits outside the `for` loop, so the last model in the list always "won" (Gradient Boosting, since it is last). Indent it
into the loop, and exclude the SVM from the choice, since RFECV cannot use it:

```python
  for model_name, model in single_models:
    model.fit(X_train, y_train)
    ...
    metrics = {...}
    all_models_metrics[model_name] = metrics          # <- indent: one level deeper, inside the loop

  best_model_name = max([n for n in all_models_metrics if n != "svm"],
                        key=lambda name: all_models_metrics[name]["f1_score"])
```

**2. `performance_df_k_fold` held the three train/test splits, not the k-fold results.** In `diagnostic_agents_pipeline`,
replace the block that builds it from `diagnostic_results` with the real per-fold results:

```python
  performance_df_k_fold = (fold_df.assign(Experiment=lambda d: "Fold " + d["Fold"].astype(str))
                                  .drop(columns="Fold")[["Experiment", "Agent"] + KFOLD_METRICS])
```

The supervisor already concatenates it with the split results, so each agent's reliability is then computed from
**3 splits + 5 folds = 8 evaluations**. Before the fix the three splits were simply counted twice, which changed nothing,
so the old weights were effectively based on the three splits alone and the cross-validation never influenced them.
**Expect the fusion weights (and sometimes the selected features) to change.**

To reproduce the old behaviour for comparison, train with `--selector gradient_boosting --reliability splits`.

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
| The form no longer asks for something (e.g. Sex) | RFE removed it from the model, so it is not requested. |
| `ModuleNotFoundError: hd_nn` / `hd_core` | Those two files must sit next to `app.py` (and next to `train_and_save.py` for training). |
| Page can't be reached at localhost:8501 | See the note under Step 2: it only works on the machine running the app. |
| Port 8501 already in use | `streamlit run app.py --server.port 8600`, then open `http://localhost:8600`. |
| Training: "PyTorch is required" | Only needed for training (preinstalled in Colab). Locally: `pip install torch`. |

## Notes on how the app relates to your notebook

- **Same preprocessing:** `hd_core.py` is a refactor of Pipeline 2; on test data it produced train/test matrices identical to the notebook's own code.
- **Cross-validation:** the 5-fold results now feed the supervisor's reliability scores together with the three train/test splits (see the two bug fixes above), and are also shown in their own table and chart. Cross-validation runs on the RFE-selected features, as in the notebook.
- **Neural network, no PyTorch at run time:** after training, the CairTinyNN inside Agent A is frozen into an equivalent NumPy version (`hd_nn.NumpyCairTinyNN`). The script checks that Agent A's probabilities are unchanged (differences ~1e-8) and aborts if not. The app therefore needs no PyTorch.
- **Seeded network:** the notebook's network is unseeded; the script seeds it with `--seed` (default 42) so retraining is reproducible. Results will differ very slightly from any single notebook run for that reason.
- **SHAP:** as in the notebook's Pipeline 5, the explanation comes from the selector model (Gradient Boosting) trained on the RFE-selected features of a plain 85/15 split, using unscaled values. It is a separate model from the agents, so it is a guide to what drives the estimate, not an exact breakdown of the fused score.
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
