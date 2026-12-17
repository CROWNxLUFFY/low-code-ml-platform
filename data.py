"""Bounded, schema-aware CSV ingestion and synthetic demo datasets."""
import csv
import io
import numpy as np
import pandas as pd

MAX_CSV = 1_800_000
MAX_ROWS = 10_000
MAX_COLS = 40
MAX_CELL = 500

class InputError(ValueError):
    """An actionable user input issue."""


def read_csv(raw):
    if not raw or len(raw) > MAX_CSV:
        raise InputError("Choose a non-empty CSV under 1.8 MB.")
    try:
        text = raw.decode("utf-8-sig")
        if "\x00" in text:
            raise InputError("CSV contains binary data. Save it as UTF-8 CSV.")
        rows = csv.reader(io.StringIO(text), strict=True)
        header = [c.strip() for c in next(rows)]
        if not 1 <= len(header) <= MAX_COLS or any(not c or len(c) > 100 for c in header):
            raise InputError("Use 1–40 non-empty column names (100 characters maximum).")
        if len(set(header)) != len(header):
            raise InputError("Column names must be unique.")
        values = []
        for row in rows:
            if not row or all(not c.strip() for c in row):
                continue
            if len(row) != len(header):
                raise InputError(f"Row {rows.line_num} does not match the header's column count.")
            if len(values) >= MAX_ROWS:
                raise InputError("Use at most 10,000 data rows.")
            if any(len(c) > MAX_CELL for c in row):
                raise InputError("Each cell must contain at most 500 characters.")
            values.append([c.strip() if c.strip() else np.nan for c in row])
    except (UnicodeError, csv.Error, StopIteration) as exc:
        raise InputError("Invalid CSV. Use a UTF-8 comma-delimited file with a header.") from exc
    if not values:
        raise InputError("CSV has no data rows.")
    return pd.DataFrame(values, columns=header)


def numeric(series):
    observed = series.dropna()
    if observed.empty:
        return False
    converted = pd.to_numeric(observed, errors="coerce")
    return bool(converted.notna().all() and np.isfinite(converted.astype(float)).all())


def profile(df):
    rows = len(df)
    columns = []
    for name in df:
        s = df[name]
        columns.append({"name": name, "type": "Numeric" if numeric(s) else "Categorical",
                        "missing": int(s.isna().sum()), "unique": int(s.nunique())})
    return {"rows": rows, "columns": len(df.columns), "missing": int(df.isna().sum().sum()),
            "duplicates": int(df.duplicated().sum()), "profile": columns,
            "preview": df.head(12).fillna("").values.tolist()}


def schema_for(X):
    kinds = {c: "numeric" if numeric(X[c]) else "categorical" for c in X}
    empty = [c for c in X if X[c].isna().all()]
    if empty:
        raise InputError("Remove empty feature columns: " + ", ".join(empty))
    categories = [int(X[c].nunique()) for c in X if kinds[c] == "categorical"]
    if any(n > 50 for n in categories) or sum(categories) + len(X.columns) > 500:
        raise InputError("Categorical features exceed the category limit (50 per column, 500 encoded features total). Exclude IDs or free text.")
    return kinds


def align(df, kinds):
    absent = [name for name in kinds if name not in df]
    if absent:
        raise InputError("Missing required feature columns: " + ", ".join(absent))
    data = df[list(kinds)].copy()
    for name, kind in kinds.items():
        if kind == "numeric":
            converted = pd.to_numeric(data[name], errors="coerce").astype(float)
            if ((data[name].notna() & converted.isna()) | (converted.notna() & ~np.isfinite(converted))).any():
                raise InputError(f"Feature '{name}' expects finite numeric values or blanks.")
            if converted.dropna().abs().gt(1e12).any():
                raise InputError(f"Feature '{name}' contains values outside the supported ±1 trillion range.")
            data[name] = converted
        else:
            data[name] = data[name].astype(object)
    return data


def sample(task):
    rng = np.random.default_rng(42)
    n = 240
    if task == "classification":
        visits = rng.integers(1, 20, n)
        tenure = rng.integers(1, 48, n)
        spend = rng.normal(70, 22, n).clip(5).round(2)
        plan = rng.choice(["Basic", "Plus", "Premium"], n)
        churn = (visits * -0.8 + spend * .10 - tenure * .10 + (plan == "Basic") * 3 + rng.normal(0, 2, n) > 0)
        df = pd.DataFrame({"MonthlyVisits": visits, "TenureMonths": tenure,
                           "MonthlySpend": spend, "Plan": plan, "Churn": np.where(churn, "Yes", "No")})
    elif task == "regression":
        area = rng.integers(400, 3000, n)
        rooms = rng.integers(1, 6, n)
        age = rng.integers(0, 45, n)
        zone = rng.choice(["North", "Central", "South"], n)
        price = (area * 1.8 + rooms * 100 - age * 12 + (zone == "Central") * 350 + rng.normal(0, 180, n)).round(2)
        df = pd.DataFrame({"AreaSqFt": area, "Rooms": rooms, "AgeYears": age, "Zone": zone, "PriceIndex": price})
    elif task == "clustering":
        g = rng.integers(0, 3, n)
        df = pd.DataFrame({"AnnualSpend": (rng.normal(500 + g * 800, 100)).round(2),
                           "Orders": rng.normal(7 + g * 10, 2).clip(1).round(),
                           "AverageBasket": rng.normal(50 + g * 25, 7).round(2)})
    else:
        raise InputError("Unknown example dataset.")
    return df.to_csv(index=False).encode()
