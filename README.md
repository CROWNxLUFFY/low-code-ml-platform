# ML Studio — Low-Code ML Platform

A no-code machine learning workspace for exploring CSV datasets, training and comparing machine learning models, evaluating results and generating predictions.

Developed by **ANV Abhijit**, Computer Science (Data Science). This upgrade replaces the original Streamlit prototype with a modular Flask application and a responsive HTML/CSS/JavaScript dashboard. No paid AI API, account, database or persistent server filesystem is required.

## Features

| Module | Techniques | Output |
| --- | --- | --- |
| Dataset explorer | CSV validation and schema inference | Rows, columns, blank cells, duplicates, cardinality and preview |
| Classification | Random Forest, Logistic Regression, Decision Tree | Accuracy, balanced accuracy, macro F1, baseline, confusion matrix and per-class metrics |
| Regression | Linear Regression, Ridge Regression, Random Forest | MAE, RMSE, R², baseline and actual-vs-predicted chart |
| Clustering | K-Means, numeric scaling, PCA | Silhouette score, Davies–Bouldin index, inertia, cluster sizes and 2D projection |
| Model comparison | Stratified or random cross-validation inside training split | Ranked candidate algorithms by balanced accuracy or RMSE |
| Preprocessing | ColumnTransformer, Pipeline, median imputation, categorical sentinel, one-hot encoding | Reusable schema-aware transformations fitted on training data |
| Prediction | Authenticated model artifact and batch CSV | Original rows plus predictions/cluster assignments |
| Export | Signed model files, JSON reports, prediction CSV | Downloadable results; no stored model server-side |

## Quick demo

1. Load a built-in synthetic example: **Customer churn**, **Property price** or **Customer groups**.
2. Review the column profile. Select the task, target (for supervised tasks), input features and test split or cluster count.
3. Choose automatic model comparison or a single algorithm. Train and inspect the results.
4. Export the evaluation report and signed model. The just-trained model is also available in Predictions.
5. Supply a new CSV with all required feature headers, generate predictions, and download the full CSV.

The samples are deterministic synthetic educational datasets. Performance on these datasets is not evidence of performance in production.

## Run locally

Use Python 3.12; the dependency versions were tested together on this version.

```bash
git clone https://github.com/CROWNxLUFFY/low-code-ml-platform.git
cd low-code-ml-platform
git checkout feature/ml-studio-upgrade
python -m venv .venv
```

Activate the virtual environment: Windows PowerShell `.\.venv\Scripts\Activate.ps1`; macOS/Linux `source .venv/bin/activate`.

```bash
python -m pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000. To reuse exported models between restarts, generate a stable random key:

```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

Set it in your shell as `MODEL_SIGNING_KEY` (PowerShell: `$env:MODEL_SIGNING_KEY="your-generated-key"`; Bash: `export MODEL_SIGNING_KEY="your-generated-key"`). Never commit the actual key. Without it local development generates an ephemeral per-process key; models become invalid after restart.

## Deploy to Vercel

The root `app.py` exports a Flask app; `public/` contains static assets. Import this repository into Vercel, choose the upgraded branch and Python 3.12 runtime (the repo includes `.python-version`). No custom frontend build is necessary.

Before enabling public access:

- Set a unique, securely generated `MODEL_SIGNING_KEY` (minimum 32 characters) in Vercel environment variables. Configure distinct preview and production keys. Signing is required on Vercel to export and import models.
- Verify a preview deployment using all three sample datasets, including model export and prediction across requests.
- Apply deployment-level request throttling and monitoring; the application has bounded requests and model complexity, but is not a distributed rate limiter. Free-tier and function-duration limits may apply.
- Do not upload personal, confidential or regulated data to a public demo. No CSV/model data is stored by the application, but requests still transit and are processed by the hosting provider. A downloaded model may contain information about training categories and fitted parameters.

Hosting is not configured automatically by this repository. Vercel's runtime and bundle limits must be verified on the first deployment.

## Dataset requirements

UTF-8 comma-delimited CSV, unique non-empty column names, at most 1.8 MB, 10,000 rows, 40 columns, 500 characters per cell. Training requires at least 20 rows. Exact duplicates are reported, not automatically removed. IDs/free text should be excluded; categorical cardinality is capped at 50 per feature, 500 encoded features total. A numeric feature accepts finite numeric values (within ±1 trillion) or blanks. Prediction columns may be reordered and extra columns are preserved.

Classification: 2–12 distinct classes, at least four examples per class, all classes present in both training and held-out test sets. Regression: a finite varying numeric target. Both supervised tasks require non-blank targets. Clustering: 2–10 clusters and at least that many distinct preprocessed rows. Blank selected features are imputed, but entirely empty features in the training subset must be removed. Duplicate rows can inflate random-split metrics; use independent, representative data.

## Architecture

```mermaid
flowchart TD
  U[Browser · HTML / CSS / JavaScript] --> F[Flask API]
  F --> V[Validate and profile CSV]
  V --> P[Preprocessing pipeline]
  P --> CV[Train / cross-validate supervised models]
  P --> K[K-Means]
  CV --> H[Held-out evaluation]
  K --> C[Internal clustering evaluation]
  H --> R[Interactive results and JSON report]
  C --> R
  CV --> S[HMAC-authenticated skops artifact]
  K --> S
  S --> U
  U --> I[Verify model signature and predict]
  I --> X[Prediction CSV]
```

The original prototype's arbitrary pickle loader and shared `model.pkl` file are removed. Models are skops artifacts compressed and HMAC-signed by the issuing deployment. Signature verification occurs before model deserialization; allowed additional types are narrowly scoped. Key rotation or dependency changes require retraining. Models are not encrypted; only use non-sensitive data.

## Tests and structure

```bash
python -m unittest discover -s tests -v
node --check public/app.js
```

```text
app.py                 Flask endpoints, limits, security headers
data.py                CSV validation, quality profiling, sample generation
engine.py              Preprocessing, model training, evaluation, prediction
artifacts.py           Authenticated model serialization
templates/index.html   Dashboard shell
public/                Styling and browser-side interaction
tests/                 Automated end-to-end API and engine regression tests
docs/                  Technical explanation and release checklist
.github/workflows/     GitHub Actions continuous integration
```

See [technical notes](docs/technical-guide.md) for ML assumptions, limitations and interview discussion.
