# Engineering review — ML Studio

This is a portfolio educational application, rather than an enterprise AutoML platform or a formal security-certified service. The implementation favors explicit configuration, reproducibility and bounded workloads.

| Area | Before upgrade | Current implementation | Further work |
|---|---|---|---|
| Workflow | Single Streamlit screen with basic training and prediction | Separate dataset, training, evaluation and inference sections in a Flask dashboard | External labeled test mode and configurable validation strategies |
| Data quality | Pandas loading with limited validation | Strict UTF-8 CSV parser, profile, feature schema, size/row/column/cell bounds and actionable errors | Configurable type overrides, robust drift detection and missingness policies |
| Preprocessing | pd.get_dummies before split | ColumnTransformer Pipeline; train-only numeric median/scaler and categorical imputer/encoder fits | Feature engineering, configurable transformations, high-cardinality techniques |
| Supervised training | Single algorithm, no systematic comparison | Three candidates per supervised task; cross-validation only on training partition, independent holdout and baseline | Hyperparameter tuning, nested CV, grouped/time-aware splitting, calibration |
| Clustering | Fixed k=3, raw numeric features | Configurable K-Means, standardized data, internal metrics and PCA plot | Alternative clustering methods and stability-based comparisons |
| Model persistence | Shared model.pkl, arbitrary pickle import | Signed skops artifact containing the fitted pipeline and schema; verifies HMAC before load | Model compatibility migration, encryption where needed and durable model registry |
| Privacy | Local shared model filename | No explicit permanent uploaded file/model storage by app; data processed per request | Authentication, privacy review, tenant isolation and documented retention controls if storage is added |
| Security | Arbitrary model loader | Artifact verification, request bounds, security headers and spreadsheet-safe CSV output | Dependency vulnerability scanning, formal security review, deployment-level request limits and monitoring |
| Reproducibility | No fixed random split | Seed 42, pinned direct dependencies, GitHub Actions and synthetic demo datasets | Transitive lockfile, performance/load tests, browser A/B and accessibility testing |
| Deployment | Streamlit-only prototype | Linked GitHub repository and Vercel Flask deployments with distinct signing secrets | Alerting and a tested rollback procedure; ingress rate limiting |

## Release evidence

- Local automated regression suite: nine test methods passed, including all seven supported estimator/task combinations, signed artifact round-trips, invalid data and tamper rejection.
- JavaScript syntax checks passed.
- Upgrade branch GitHub Actions run passed prior to merge.
- Production API smoke test: each of classification, regression and clustering independently passed profile, training, artifact export and prediction for the built-in 240-row synthetic sample.
- Production root and /api/health responded successfully.
- UI visual browser inspection and performance load testing remain unverified. Production is a public portfolio demo, not a guaranteed SLA service.

## Why a stateless architecture works here

Unlike Smart E-Commerce Insights, which stores uploads temporarily to serve later analytics calls, this application supplies the selected CSV with profile/train and supplies a CSV plus authenticated artifact with prediction. Requests do not need a dataset identifier in a remote object store. Downloads let the user retain the artifacts externally. No Supabase service is configured or accessed.

This design avoids database setup and retention logic but does not offer persistent experiment history, accounts or shared trained models. Model files carry information about fitted parameters and feature categories; they are not encrypted. Hosting-provider processing occurs even without application persistence.

## Key engineering decisions and limits

- **Bounded workload:** 1.8 MB per CSV, 1.4 MB per model artifact, 3.5 MB total request body; 10,000 data rows, 40 columns, 2–10 clusters, constrained categorical features, capped model depth/trees and one numerical worker. The prediction JSON response is limited to 3.8 MB.
- **Model selection:** candidates are selected using training-subset CV. The trained artifact does not use the internal holdout, so a separate test dataset can be used for genuinely independent inference if prepared correctly.
- **Stateless artifact authenticity:** versioned magic, HMAC-SHA256 and compressed supported skops data. Signature checked before decompression/deserialization; the key belongs only to the deployment. This guards modified/foreign artifacts, not all possible vulnerabilities.
- **Headers and cross-site handling:** CSP, anti-framing, nosniff, no-referrer, no-store for API responses; POSTs marked cross-site by browsers are rejected. This is not an API authentication or distributed throttling system.
- **Export safety:** formula-like text is neutralized when generating prediction CSVs, with ordinary signed numeric text kept intact.
- **Evaluation limits:** random splits are unsuitable for time-ordered or repeated group data; duplicate rows can leak across folds. Silhouette is sampled for larger datasets, feature importance is non-causal and charts display subsets.

See [release and deployment](release-checklist.md) for hosting practices, [project documentation](project-documentation.md) for design details and [interview guide](interview-guide.md) for concise explanations.
