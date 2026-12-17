"""Leakage-aware preprocessing, model selection, evaluation and inference."""
import math
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix,
    precision_recall_fscore_support, mean_absolute_error, mean_squared_error, r2_score,
    silhouette_score, davies_bouldin_score)
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits
from data import InputError, schema_for, align

SEED = 42
MODELS = {
    "classification": {"Random Forest": RandomForestClassifier(n_estimators=35, max_depth=8, random_state=SEED, n_jobs=1),
                       "Logistic Regression": LogisticRegression(max_iter=500, random_state=SEED),
                       "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=SEED)},
    "regression": {"Linear Regression": LinearRegression(), "Ridge Regression": Ridge(alpha=1),
                   "Random Forest": RandomForestRegressor(n_estimators=35, max_depth=8, random_state=SEED, n_jobs=1)},
}


def clean_num(v):
    return round(float(v), 6) if math.isfinite(float(v)) else None


def preprocess(kinds):
    n = [c for c, k in kinds.items() if k == "numeric"]
    c = [c for c, k in kinds.items() if k == "categorical"]
    parts = []
    if n:
        parts.append(("numeric", Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                                         ("scale", StandardScaler())]), n))
    if c:
        parts.append(("categorical", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="(missing)")),
                                             ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), c))
    return ColumnTransformer(parts, verbose_feature_names_out=False)


def pipe(kinds, estimator):
    return Pipeline([("preprocess", preprocess(kinds)), ("estimator", clone(estimator))])


def train(df, config):
    if not isinstance(config, dict):
        raise InputError("Training configuration must be an object.")
    task = config.get("task")
    target = config.get("target")
    features = config.get("features")
    if task not in (*MODELS, "clustering"):
        raise InputError("Select a supported task.")
    if not isinstance(features, list) or not features or not all(isinstance(c, str) for c in features) or len(set(features)) != len(features) or any(c not in df for c in features):
        raise InputError("Select at least one unique feature from the dataset.")
    if len(df) < 20:
        raise InputError("Use at least 20 rows for reliable training and evaluation.")
    if task != "clustering" and (not isinstance(target, str) or target not in df or target in features):
        raise InputError("Select a target column separate from the features.")
    warnings = []
    if int(df.duplicated().sum()):
        warnings.append("Exact duplicate rows may leak between random train/test splits. Review duplicates before interpreting scores.")
    if any(df[c].nunique() <= 1 for c in features):
        warnings.append("One or more selected features are constant; exclude them if possible.")
    with threadpool_limits(limits=1):
        if task == "clustering":
            return cluster(df, features, config, warnings)
        return supervised(df, task, target, features, config, warnings)


def supervised(df, task, target, features, cfg, warnings):
    y = df[target]
    if y.isna().any():
        raise InputError("Target contains blank values. Remove or correct those rows before training.")
    if task == "regression":
        y = pd.to_numeric(y, errors="coerce").astype(float)
        if not np.isfinite(y).all() or y.abs().gt(1e12).any() or y.nunique() < 2:
            raise InputError("Regression target must contain varying, finite numeric values within ±1 trillion.")
    else:
        counts = y.value_counts()
        if not 2 <= len(counts) <= 12 or counts.min() < 4:
            raise InputError("Classification requires 2–12 classes with at least four rows in every class.")
    pct = cfg.get("test_pct", 20)
    if type(pct) is not int or pct not in (20, 25, 30, 35, 40):
        raise InputError("Test split must be 20, 25, 30, 35 or 40 percent.")
    try:
        Xtr, Xte, ytr, yte = train_test_split(df[features], y, test_size=pct/100,
            random_state=SEED, stratify=y if task == "classification" else None)
    except ValueError as exc:
        raise InputError("Not enough rows per class for the chosen split. Increase the dataset or adjust the split.") from exc
    if task == "classification" and (yte.nunique() != y.nunique() or ytr.nunique() != y.nunique()):
        raise InputError("Every class must appear in both train and test. Add examples or adjust the split.")
    kinds = schema_for(Xtr)
    Xtr, Xte = align(Xtr, kinds), align(Xte, kinds)
    selected = cfg.get("model", "Compare automatically")
    if selected not in ("Compare automatically", *MODELS[task]):
        raise InputError("Select a supported model for this task.")
    folds = min(3, int(ytr.value_counts().min())) if task == "classification" else 3
    if folds < 2:
        raise InputError("Not enough training examples per class for cross-validation.")
    splitter = (StratifiedKFold(folds, shuffle=True, random_state=SEED) if task == "classification"
                else KFold(folds, shuffle=True, random_state=SEED))
    scoring = "balanced_accuracy" if task == "classification" else "neg_root_mean_squared_error"
    candidates = MODELS[task] if selected == "Compare automatically" else {selected: MODELS[task][selected]}
    results = []
    for name, estimator in candidates.items():
        scores = cross_val_score(pipe(kinds, estimator), Xtr, ytr, cv=splitter, scoring=scoring, error_score="raise")
        results.append({"model": name, "score": clean_num(scores.mean() if task == "classification" else -scores.mean()),
                        "std": clean_num(scores.std())})
    results.sort(key=lambda r: r["score"], reverse=task == "classification")
    winner = results[0]["model"]
    model = pipe(kinds, MODELS[task][winner]).fit(Xtr, ytr)
    pred = model.predict(Xte)
    if task == "classification":
        baseline = DummyClassifier(strategy="most_frequent").fit(Xtr, ytr).predict(Xte)
        labels = sorted(y.unique())
        metrics = {"Accuracy": clean_num(accuracy_score(yte, pred)), "Balanced accuracy": clean_num(balanced_accuracy_score(yte, pred)),
                   "Macro F1": clean_num(f1_score(yte, pred, average="macro")), "Baseline accuracy": clean_num(accuracy_score(yte, baseline))}
        precision, recall, f1, support = precision_recall_fscore_support(yte, pred, labels=labels, zero_division=0)
        details = {"labels": labels, "confusion": confusion_matrix(yte, pred, labels=labels).tolist(),
                   "class_report": [{"label": str(label), "precision": clean_num(p), "recall": clean_num(q), "f1": clean_num(f), "support": int(n)} for label,p,q,f,n in zip(labels,precision,recall,f1,support)]}
    else:
        baseline = DummyRegressor(strategy="mean").fit(Xtr, ytr).predict(Xte)
        metrics = {"MAE": clean_num(mean_absolute_error(yte, pred)), "RMSE": clean_num(np.sqrt(mean_squared_error(yte, pred))),
                   "R²": clean_num(r2_score(yte, pred)) if yte.nunique() > 1 else None,
                   "Baseline RMSE": clean_num(np.sqrt(mean_squared_error(yte, baseline)))}
        details = {"points": [{"actual": clean_num(a), "predicted": clean_num(b)} for a,b in list(zip(yte, pred))[:300]]}
    est = model.named_steps["estimator"]
    importance = []
    if hasattr(est, "feature_importances_"):
        try:
            names = model.named_steps["preprocess"].get_feature_names_out()
            importance = sorted([{"feature": str(n), "value": clean_num(v)} for n,v in zip(names, est.feature_importances_)], key=lambda r:r["value"], reverse=True)[:15]
        except ValueError:
            pass
    report = {"task": task, "model": winner, "target": target, "features": kinds,
              "train_rows": len(Xtr), "test_rows": len(Xte), "cv_folds": folds,
              "cv_metric": "Balanced accuracy (higher is better)" if task == "classification" else "RMSE (lower is better)",
              "comparison": results, "metrics": metrics, "details": details,
              "importance": importance, "warnings": warnings}
    return report, {"pipeline": model, "task": task, "features": kinds, "target": target}


def cluster(df, features, cfg, warnings):
    kinds = schema_for(df[features])
    X = align(df[features], kinds)
    prep = preprocess(kinds)
    matrix = prep.fit_transform(X)
    k = cfg.get("clusters", 3)
    if type(k) is not int or not 2 <= k <= 10 or k >= len(X):
        raise InputError("Choose 2–10 clusters, fewer than the row count.")
    if len(np.unique(matrix, axis=0)) < k:
        raise InputError("Not enough distinct preprocessed rows for that number of clusters.")
    estimator = KMeans(n_clusters=k, random_state=SEED, n_init=10)
    labels = estimator.fit_predict(matrix)
    if len(np.unique(labels)) != k:
        raise InputError("K-Means found fewer clusters than requested. Try a smaller number.")
    model = Pipeline([("preprocess", prep), ("estimator", estimator)])
    score = silhouette_score(matrix, labels, sample_size=min(1000, len(matrix)), random_state=SEED)
    coordinates = PCA(n_components=2, random_state=SEED).fit_transform(matrix) if matrix.shape[1] >= 2 else np.column_stack([matrix[:,0], np.zeros(len(matrix))])
    rng = np.random.default_rng(SEED)
    sample_ids = rng.choice(len(X), size=min(500,len(X)), replace=False)
    report = {"task": "clustering", "model": "K-Means", "target": None, "features": kinds,
              "train_rows": len(X), "test_rows": 0, "comparison": [], "importance": [], "warnings": warnings,
              "metrics": {"Silhouette": clean_num(score), "Davies–Bouldin": clean_num(davies_bouldin_score(matrix, labels)),
                          "Inertia": clean_num(estimator.inertia_), "Clusters": k},
              "details": {"sizes": [{"cluster": i, "rows": int((labels == i).sum())} for i in range(k)],
                          "points": [{"x": clean_num(coordinates[i,0]), "y": clean_num(coordinates[i,1]), "cluster": int(labels[i])} for i in sample_ids]}}
    return report, {"pipeline": model, "task": "clustering", "features": kinds, "target": None}


def predict(bundle, df):
    X = align(df, bundle["features"])
    with threadpool_limits(limits=1):
        pred = bundle["pipeline"].predict(X)
    out = df.copy()
    name = "Cluster" if bundle["task"] == "clustering" else "Prediction"
    while name in out:
        name += "_new"
    out[name] = pred
    return out, name
