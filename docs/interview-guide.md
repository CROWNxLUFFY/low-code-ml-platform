# ML Studio — Interview and Viva guide

## 45-second explanation

I developed ML Studio, a low-code machine learning platform deployed on Vercel. Users upload a CSV and choose classification, regression or clustering, select features, and train models without writing code. I implemented reusable scikit-learn pipelines for missing-value imputation, feature scaling and categorical encoding. In supervised learning, I compare supported algorithms with cross-validation on the training partition and evaluate the selected model on a held-out test partition. For clustering, I use K-Means, internal metrics and PCA visualization. I built a Flask backend and HTML, CSS and JavaScript frontend; the platform exports authenticated portable model files and supports batch inference on a new CSV. It doesn't require a database or Supabase because it processes data per request rather than keeping permanent uploaded files.

## What I used and why

| Component | Purpose |
|---|---|
| Flask | Routes HTTP requests to validation, training, and inference functions |
| Pandas | Tabular data structures, profiling, feature selection and CSV exports |
| NumPy and SciPy | Numerical operations supporting preprocessing, clustering and ML algorithms |
| scikit-learn | ColumnTransformer, Pipeline, imputers, scaling, encoding, estimators, cross-validation and metrics |
| skops | Supported model serialization format, authenticated separately before loading |
| HMAC-SHA256 | Validate artifact origin and integrity with a server-only signing key |
| HTML/CSS/JS | Responsive, interactive dashboard and API requests |
| GitHub Actions | Automated tests and JavaScript syntax checks |
| Vercel | Serverless Flask hosting with Git-linked releases |

## Questions and answers

**What is low-code machine learning?** A user interface abstracts code and guides users through dataset selection, preprocessing, model training, evaluation and prediction while the backend implements these operations programmatically.

**What is the difference between classification, regression and clustering?** Classification predicts a discrete label (e.g. churn/no churn); regression predicts a numeric target (e.g. price); clustering identifies groups without target labels.

**What algorithms are included?** Random Forest, Logistic Regression and Decision Tree for classification; Linear Regression, Ridge and Random Forest Regressor for regression; K-Means for clustering. They use fixed configurations. Automatic comparison does not mean unrestricted AutoML or hyperparameter optimization.

**Why standardize numeric values?** Features can have different magnitudes. Standardization centers numeric features and scales them to comparable variability, particularly important for K-Means distances and regularized linear models.

**What does one-hot encoding do?** It converts a categorical feature into binary indicator columns, avoiding a misleading numerical order. New categories are ignored by the fitted encoder and represented by all-zero indicators for that feature.

**Why use median imputation?** It replaces missing numeric entries with a central value less sensitive to extremes than the mean. A consistent missing-category marker handles blanks in categorical features.

**Why is the fitted pipeline saved along with the model?** Predictions need the same preprocessing and schema as training. Re-fitting transformations on the prediction dataset could produce different scaling or category columns, leading to incorrect inference.

**What is data leakage?** Information unavailable at intended prediction time enters model fitting or model selection. I split raw data first, fit transformations separately inside training folds, and reserve a holdout to evaluate the selected model. Duplicates, grouped records and time-dependent data still need appropriate validation.

**What is cross-validation?** Divide the training subset into several folds, train on the remaining folds and validate on the selected fold. Repeat and average the scores. The app uses stratified CV for classification (two or three folds) and three-fold CV for regression.

**How does the platform choose the best model?** It ranks the classification candidates by mean balanced accuracy, or regression by lowest mean RMSE, on cross-validation folds. It then fits the winner on the complete internal training partition and evaluates the held-out partition.

**Why not compare using the held-out test set?** Repeatedly choosing models on a test set makes it part of selection and can bias the reported test performance. Cross-validation is for selection; the holdout is for evaluation.

**What is the classification baseline?** Predict the most frequent class among training examples for every held-out row. A complex model should be judged relative to this simple alternative.

**What is the regression baseline?** Predict the mean training target for every held-out row and calculate its RMSE. This provides context for model error.

**Accuracy vs balanced accuracy?** Accuracy is the fraction of all examples predicted correctly. Balanced accuracy averages class recall, so performance on minority classes has more influence.

**Precision, recall and F1?** Precision is TP/(TP+FP), recall is TP/(TP+FN), and F1 is their harmonic mean. Macro F1 calculates each class's F1 and averages equally. In the confusion matrix, rows are actual and columns predicted.

**MAE, RMSE and R²?** MAE is mean absolute error; RMSE is the root of mean squared error, giving more weight to large errors; R² measures improvement in squared-error terms relative to a constant mean baseline. R² may be negative.

**How does K-Means work?** Starting with centroids, assign each point to its nearest centroid, update each centroid to the mean of its assigned points, and iterate. The app lets the user choose 2–10 clusters and uses ten initializations.

**How do you evaluate K-Means?** Use internal metrics: silhouette reflects cohesion and separation, Davies–Bouldin compares cluster scatter/separation and inertia is within-cluster squared distance. There is no accuracy metric without ground-truth classes.

**Why PCA?** Principal Component Analysis finds orthogonal linear directions that capture variance. I use it only for a two-dimensional visualization of transformed data; K-Means fits the full transformed features.

**Is feature importance explainable AI?** Tree impurity importance suggests which encoded features contributed to splits; it can be biased and is not causal evidence. The app reports it only where the selected estimator supports it.

**Why use signed model artifacts instead of pickle?** Arbitrary pickle loading can execute code. The application accepts an internally issued skops artifact, checks its server-generated HMAC before loading, and restricts supported serialization types. Models are not encrypted and the signing key must remain private.

**Why no Supabase in this project when Smart E-Commerce Insights uses it?** That analytics application uses temporary storage and database-backed request quotas. ML Studio works as a stateless learning workspace: uploads are supplied with each request, fitted pipelines travel as signed downloads, and the user holds files. A database is not required for the current workflow.

**Can it evaluate my separate test.csv?** Predictions may use an independent labeled CSV; an existing target is excluded from model inputs and preserved in output. The dashboard's automatic metrics currently refer to its internal holdout. An integrated external-test evaluation mode is future scope, as is refitting on all provided training rows after model selection.

**What are your project's limitations?** It is an educational structured-data platform with fixed algorithm settings, upload bounds and no authentication, model registry, durable storage, or distributed rate limiter. Random splits must be replaced for temporal or grouped datasets. Results are not guaranteed across new data populations.

## Resume summary

Developed a low-code machine learning platform for CSV-based classification, regression and clustering using Flask and scikit-learn. Implemented reusable preprocessing pipelines, cross-validation-based model comparison, held-out evaluation, interactive metrics, authenticated model artifacts and schema-aware batch inference; deployed on Vercel with automated regression tests.

## Quick demo script for an interview

1. Load **Customer churn** and show row counts, column profile and missing/duplicate checks.
2. Choose Classification, Churn as target, the four input fields, Compare automatically, and 20% test split.
3. Train; explain cross-validation ranking, selected model, baseline, balanced accuracy and confusion matrix.
4. Download the signed model and JSON evaluation report.
5. Use the exported model with a schema-compatible CSV in Predictions and download the CSV output.
6. Show regression or clustering with its appropriate metrics.
7. Explain the no-Supabase architecture, file boundaries, signature verification, and realistic limitations.
