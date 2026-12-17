# ML Studio — Project documentation

**Project:** Low-Code ML Platform  
**Developer:** ANV Abhijit | Computer Science (Data Science)  
**Live application:** https://low-code-ml-platform.vercel.app/  
**Source:** https://github.com/CROWNxLUFFY/low-code-ml-platform

## 1. Abstract

ML Studio is a low-code machine learning workspace that allows users to explore tabular CSV datasets, select a machine learning task, configure input features and train models without writing code. It supports supervised classification and regression, along with unsupervised K-Means clustering. A reusable scikit-learn preprocessing pipeline handles numeric scaling, missing feature values and categorical encoding. The platform provides model comparison, task-specific evaluation, visualizations, signed portable model artifacts and batch prediction exports. The application is implemented with a Flask backend and a responsive HTML, CSS and JavaScript frontend, deployed on Vercel. It is stateless and requires neither Supabase nor another database.

## 2. Problem statement and objectives

Using conventional machine learning tools often requires users to write data-ingestion code, configure preprocessing, choose an algorithm, split data, evaluate models, persist the fitted pipeline and manage inference schemas. This raises the barrier for students and users who want to experiment with small, structured datasets.

ML Studio aims to:
- Make the fundamental tabular machine learning workflow accessible through a browser.
- Validate uploaded data and explain its structure before training.
- Apply consistent, reusable feature transformations without learning preprocessing statistics from held-out data.
- Compare supported models using training-only cross-validation and evaluate the selected supervised model on an independent internal holdout.
- Provide interpretable evaluation metrics, baselines and visual diagnostics.
- Reuse signed models for schema-compatible prediction datasets without storing files permanently on the server.
- Offer a reproducible educational portfolio project with synthetic samples, pinned dependencies and automated tests.

## 3. Existing and proposed system

| Area | Original Streamlit prototype | Current ML Studio |
|---|---|---|
| Frontend | Streamlit interface | Responsive HTML/CSS/JavaScript dashboard |
| Backend | Single script | Modular Flask API plus isolated data, ML and artifact modules |
| Classification | Random Forest | Random Forest, Logistic Regression and Decision Tree |
| Regression | Linear Regression | Linear Regression, Ridge Regression and Random Forest Regressor |
| Clustering | Fixed three-cluster K-Means | K-Means with configurable 2–10 clusters, metrics and PCA visualization |
| Preprocessing | Dummy encoding and numerical selection | Schema-aware ColumnTransformer/Pipeline, imputation, scaling and one-hot encoding |
| Model comparison | Single selected method | Optional comparison of three task-specific candidates using cross-validation |
| Evaluation | Basic accuracy/MSE and cluster assignment | Holdout metrics, baselines, confusion matrix, class reports, error plots and clustering diagnostics |
| Inference | Shared pickle file and column alignment | Server-authenticated portable model with fitted transformations and feature schema |
| Hosting | Streamlit prototype | Flask on Vercel with GitHub-based deployment |
| Retention | Shared local model file | No permanent uploaded dataset or model storage by application code |

## 4. System requirements

### Functional requirements

- Load a UTF-8 comma-delimited CSV or built-in synthetic dataset.
- Display dataset size, column names and inferred types, missing values, distinct values, exact duplicate count and a preview.
- Select classification, regression or clustering, including feature selection and the required supervised target.
- Configure a supported test partition or cluster count.
- Train a single supported supervised estimator or automatically compare candidates.
- Display model-specific performance metrics, warnings and charts.
- Export a JSON evaluation report, an authenticated .mlmodel artifact when signing is configured, and prediction CSV.
- Apply a compatible artifact to another CSV while preserving extra input columns; append predictions or cluster labels.

### Nonfunctional requirements

- Input validation and bounded computational workload.
- Fit preprocessing and models consistently across training and prediction.
- Reproducible experiments with seed 42 and pinned direct dependencies.
- Sign and verify exported artifacts before loading; reject arbitrary pickle files.
- Return useful validation messages rather than silently coercing invalid feature values.
- Maintain separation of preview and production signing keys. Protect nonpublic data; this public demonstration is not an authenticated multi-tenant service.

### Software and hardware

Python 3.12; Flask, Pandas, NumPy, SciPy, scikit-learn, skops, threadpoolctl; HTML/CSS/JavaScript; Git and GitHub Actions; Vercel. A modern browser and ordinary laptop capable of running Python's scientific packages are sufficient for the bounded demo workloads. There is no GPU requirement or paid AI model dependency.

## 5. Architecture and module implementation

```mermaid
flowchart TD
    U[User in browser] --> UI[Dataset, training, evaluation and prediction workspace]
    UI --> API[Flask API]
    API --> DATA[CSV validation and profiling]
    DATA --> SEL[Feature and task selection]
    SEL --> PREP[Schema-aware ColumnTransformer]
    PREP --> SUP[Supervised training and CV]
    PREP --> UNS[K-Means clustering]
    SUP --> TEST[Held-out evaluation]
    UNS --> MET[Internal clustering metrics and PCA]
    TEST --> REPORT[Report and visualizations]
    MET --> REPORT
    SUP --> SIG[Pack and authenticate fitted pipeline]
    UNS --> SIG
    SIG --> DOWNLOAD[Download .mlmodel]
    DOWNLOAD --> PRED[Verify signature and align new CSV]
    PRED --> CSV[Prediction CSV]
    REPORT --> UI
    CSV --> UI
```

| Component | Responsibility |
|---|---|
| `templates/index.html` | Responsive dashboard layout and controls |
| `public/app.js` | Browser state, multipart requests, rendering, downloads and validation feedback |
| `public/styles.css` | Interface styling and responsive layout |
| `app.py` | Request handling, security headers, API routes, request/response limits |
| `data.py` | CSV parsing, validation, profiling, type inference, schema alignment, synthetic examples |
| `engine.py` | Preprocessing, model selection, training, evaluation and batch prediction |
| `artifacts.py` | Compress, authenticate, validate and deserialize supported model formats |
| `tests/test_platform.py` | API, algorithm, validation and artifact regression tests |
| `requirements.txt` | Pinned direct Python dependencies |

The browser holds selected files and results during the session. Each API invocation receives the data it needs; the user supplies a portable model artifact for later prediction. No database, persistent model registry, external LLM or Supabase service is required.

## 6. Data processing and ML workflow

### 6.1 Data ingestion and profiling

The platform parses UTF-8 CSV files, validates headers and row lengths, trims text, treats blank feature cells as missing and reports exact duplicate rows. It does not automatically remove duplicates. Inference of numeric versus categorical columns is based on whether all observed values can be converted into finite numbers.

Selected features must exist and must be distinct. Supervised targets are separate from input features, and targets cannot be blank. Identifier/free-text columns should be excluded to avoid inappropriate cardinality or memorization.

### 6.2 Preprocessing

| Data type | Transformation |
|---|---|
| Numeric | Median imputation followed by StandardScaler |
| Categorical | Constant missing-category imputation followed by one-hot encoding with unknown categories ignored |

ColumnTransformer selects transformations by feature type. Pipeline combines the fitted preprocessing and estimator, so both are reused during inference. Supervised type inference is based on the internal training partition; imputation, scaling and encoding states are fitted separately inside each cross-validation fold. This helps avoid leakage of transformation statistics from validation and holdout rows. It does not eliminate leakage due to inappropriate features, duplicates, repeated groups or time ordering.

### 6.3 Supervised learning

Classification predicts labels; regression predicts continuous numerical values. The user chooses an internal test split of 20%, 25%, 30%, 35% or 40%. Classification uses stratification and requires every class in training and test. Regression uses a seeded random split. Seed 42 is used for the workflow.

```mermaid
flowchart TD
    D[Raw selected feature and target rows] --> S[Split before fitting]
    S --> A[Training partition]
    S --> B[Untouched internal holdout]
    A --> CV[2–3 fold classification CV or 3-fold regression CV]
    CV --> R[Rank candidates: balanced accuracy or RMSE]
    R --> F[Fit winning pipeline on full training partition]
    F --> E[Evaluate selected model with holdout]
    B --> E
    F --> M[Export fitted pipeline and schema]
    E --> Z[Metrics, baseline and report]
```

The test partition is not used to choose the winner. For a manually selected supervised model, cross-validation evaluates that model only. There is no automated hyperparameter search; candidate settings are deliberately bounded.

### 6.4 Algorithms

| Task | Algorithm | Implementation |
|---|---|---|
| Classification | Random Forest | 35 decision trees, maximum depth 8, seeded, one worker |
| Classification | Logistic Regression | Linear class-probability model with max_iter=500, seeded |
| Classification | Decision Tree | Interpretable branching model, maximum depth 8, seeded |
| Regression | Linear Regression | Ordinary least-squares relationship between features and target |
| Regression | Ridge Regression | L2-regularized linear regression, alpha=1 |
| Regression | Random Forest | 35 regression trees, maximum depth 8, seeded, one worker |
| Clustering | K-Means | 2–10 user-selected clusters, seed 42, 10 initializations |

Random Forest averages votes or numerical outputs across trees. Logistic Regression estimates class probabilities using a linear decision function. Decision Tree learns nonlinear splitting rules. Linear Regression estimates coefficients to minimize squared error; Ridge penalizes coefficient magnitude. K-Means iteratively assigns points to nearby centroids and updates these centroids to minimize within-cluster squared distances. PCA creates a display projection, not the clustering input.

### 6.5 Model assessment

| Task | Metrics | Interpretation |
|---|---|---|
| Classification | Accuracy, balanced accuracy, macro F1, per-class precision/recall/F1/support, confusion matrix | Accuracy measures correct predictions; balanced accuracy averages class recall; macro F1 treats each class equally; support is the number of actual examples in a class |
| Regression | MAE, RMSE, R², actual-vs-predicted points | MAE/RMSE use target units; RMSE penalizes large errors more strongly; R² can be negative, and is undefined on a constant holdout target in this app |
| Clustering | Silhouette, Davies–Bouldin, inertia, sizes, PCA projection | Silhouette evaluates cluster cohesion/separation; lower Davies–Bouldin is generally better; inertia is within-cluster squared distance and tends to decrease with more clusters |

Classification comparison maximizes mean cross-validated balanced accuracy. Regression comparison minimizes mean cross-validated RMSE. Fold standard deviation describes variability, not a confidence interval. Classification baseline predicts the most frequent training class; regression baseline predicts the training target mean. Clustering labels are arbitrary group identifiers, not predicted outcomes; silhouette is computed on at most 1,000 sampled rows. Plots display up to 300 held-out regression points or 500 clustered rows, and trees show up to 15 encoded feature importances.

### 6.6 Model export and predictions

A signed .mlmodel file contains the task, fitted pipeline, selected feature types, target metadata and scikit-learn version. The server verifies its HMAC before loading and rejects a mismatched signature, wrong format, unknown unsupported type or incompatible version. A new CSV must contain every required feature by name and correct type; column order may differ. Extra columns, including a known external test target, are kept rather than used as inputs.

```mermaid
sequenceDiagram
    actor U as User
    participant B as Browser
    participant F as Flask
    participant E as ML engine
    participant A as Artifact module
    U->>B: Select dataset, task, features
    B->>F: POST /api/train (CSV + config)
    F->>E: Validate and train pipeline
    E-->>F: Metrics and fitted pipeline
    F->>A: Serialize and sign pipeline
    A-->>F: Authenticated artifact
    F-->>B: Report and downloadable model
    U->>B: Select test CSV and exported model
    B->>F: POST /api/predict (CSV + model)
    F->>A: Verify signature before loading
    A-->>F: Verified pipeline and feature schema
    F->>E: Align features and predict
    E-->>F: Rows plus output column
    F-->>B: Preview and downloadable prediction CSV
```

For a separate labeled test.csv, use the Predictions section and compare the retained target with the output column outside the application. The current dashboard reports only internal holdout evaluation; automatic evaluation of a separate labeled test file is a proposed enhancement, not an implemented feature.

## 7. API overview

| Request | Input | Purpose |
|---|---|---|
| GET / | — | Dashboard |
| GET /api/health | — | Liveness and model-export availability |
| GET /api/sample/&lt;task&gt; | classification, regression or clustering | Download deterministic synthetic CSV |
| POST /api/profile | Multipart dataset file | Schema, quality metrics and preview |
| POST /api/train | Multipart dataset file and JSON config field | Train, evaluate and return optional base64 artifact |
| POST /api/predict | Multipart dataset file and .mlmodel file | Predict, return preview and full CSV |

Input errors usually produce 400; cross-site POST requests carrying that browser signal produce 403; oversized requests produce 413. See [user and API guide](user-guide.md) for payload examples and troubleshooting.

## 8. Data protection and deployment

ML Studio has no account system or hosted file persistence. Dataset and inference requests are processed by the hosting provider; avoid confidential or regulated data on the public demo. Model artifacts are authenticated, not encrypted. Separate preview and production secrets prevent an artifact issued by one environment from being accepted in the other. The server enforces content bounds, validates signatures and restricts additional skops types. Browser headers restrict resources, framing and caching of API responses; CSV formula-like strings are neutralized on prediction export. These controls are not a full security guarantee or a substitute for authentication, abuse controls or a formal audit.

GitHub Actions runs the unit tests and JavaScript syntax check. Vercel builds the linked repository's preview and production deployments. The production deployment has been verified to serve the dashboard and health endpoint, and all three synthetic tasks were smoke-tested through profile, training, artifact export and prediction. Visual browser and load testing remain outstanding.

## 9. Testing and results

| Validation | Evidence |
|---|---|
| Automated tests | Nine test methods passed; cover all three tasks, six supervised model options, CSV validation, input schema, tampered signatures, output preservation and limits |
| JavaScript syntax | `node --check public/app.js` passed |
| GitHub Actions | Upgrade-branch test run passed before merge |
| Live production API | Profile, train, export and prediction returned success for each synthetic example; 240 prediction rows per task |

The following is a reproducible **synthetic** local example run using the built-in datasets (seed 42, automatic model comparison, default 20% supervised holdout, three clusters). It does not represent accuracy on arbitrary datasets.

| Example | Selected model | Observed metrics |
|---|---|---|
| Customer churn | Logistic Regression | Holdout accuracy 93.75%; balanced accuracy 93.49%; macro F1 0.9259; baseline accuracy 70.83%; 48 held-out rows |
| Property price | Linear Regression | MAE 154.80, RMSE 195.90, R² 0.9732; baseline RMSE 1,217.14; 48 held-out rows |
| Customer groups | K-Means | Silhouette 0.7232, Davies–Bouldin 0.3927, inertia 46.29; 240 fitted rows, 3 clusters |

## 10. Limitations and future scope

- General-purpose tabular CSV only; text, images and time-series forecasting are not specialized learning modes.
- Train/test independence depends on data preparation; group-aware and chronological validation are future work.
- Separate test-file evaluation, custom hyperparameter tuning and broader estimators are planned enhancements.
- No authentication, database, durable dataset storage, saved experiment history or model registry; Supabase or another secure database could be considered if these features become necessary.
- Tree feature importance is not causal explanation; add permutation importance or SHAP carefully in future.
- Built-in bounds limit expensive training, but distributed rate limits, load testing, deployment observability and abuse controls require additional deployment engineering.
- Preview and production artifacts use different signing keys; rotating a key or incompatible dependency versions can invalidate older artifacts.

## 11. Conclusion

ML Studio integrates data inspection, configurable preprocessing, supervised and unsupervised learning, evaluation and batch inference into a single browser workflow. Its Flask-based modular architecture and server-authenticated portable artifacts make the application deployable without a database while preserving consistent preprocessing. It demonstrates core data-science and application-engineering concepts rather than claiming enterprise-grade AutoML or guaranteed model accuracy.

## 12. Technical references

- [scikit-learn user guide](https://scikit-learn.org/stable/user_guide.html)
- [scikit-learn model persistence](https://scikit-learn.org/stable/model_persistence.html)
- [Flask documentation](https://flask.palletsprojects.com/)
- [Pandas documentation](https://pandas.pydata.org/docs/)
- [NumPy documentation](https://numpy.org/doc/)
- [Vercel Flask deployment documentation](https://vercel.com/docs/frameworks/backend/flask)
- [GitHub Actions documentation](https://docs.github.com/en/actions)
