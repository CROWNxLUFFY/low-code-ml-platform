"""Stateless Flask API and dashboard. No uploaded data is written to disk."""
import base64
import json
import os
import re
from flask import Flask, jsonify, render_template, request, Response
from werkzeug.exceptions import RequestEntityTooLarge
from data import InputError, MAX_CSV, read_csv, profile, sample
from engine import train, predict
from artifacts import pack, unpack, MAX_ARTIFACT, signing_key

app = Flask(__name__, static_folder="public", static_url_path="")
app.json.ensure_ascii = False
app.config.update(MAX_CONTENT_LENGTH=3_500_000, MAX_FORM_MEMORY_SIZE=100_000, MAX_FORM_PARTS=8)


@app.after_request
def headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Content-Security-Policy"] = "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data: blob:; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
    if request.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.before_request
def reject_cross_site():
    if request.method == "POST" and request.headers.get("Sec-Fetch-Site") == "cross-site":
        return jsonify(error="Cross-site requests are not accepted."), 403


@app.errorhandler(InputError)
def invalid(exc):
    return jsonify(error=str(exc)), 400


@app.errorhandler(RequestEntityTooLarge)
def too_large(_):
    return jsonify(error="Request exceeds 3.5 MB. Use a smaller CSV or model."), 413


def upload(name, limit):
    file = request.files.get(name)
    if not file:
        raise InputError(f"Select a {name} file.")
    raw = file.stream.read(limit + 1)
    if len(raw) > limit:
        raise InputError(f"The {name} file exceeds the size limit.")
    return raw


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/health")
def health():
    return jsonify(status="ok", model_export=bool(signing_key()))


@app.get("/api/sample/<task>")
def demo(task):
    return Response(sample(task), mimetype="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="{task}-demo.csv"'})


@app.post("/api/profile")
def inspect():
    return jsonify(profile(read_csv(upload("dataset", MAX_CSV))))


@app.post("/api/train")
def build():
    df = read_csv(upload("dataset", MAX_CSV))
    try:
        config = json.loads(request.form.get("config", "{}"))
    except (ValueError, TypeError) as exc:
        raise InputError("Training configuration is invalid.") from exc
    try:
        report, bundle = train(df, config)
    except InputError:
        raise
    except (ValueError, FloatingPointError, OverflowError) as exc:
        raise InputError("Training could not finish. Check for invalid data, insufficient rows, or extreme values.") from exc
    try:
        artifact = pack(bundle)
        report["artifact"] = base64.b64encode(artifact).decode()
    except InputError as exc:
        report["warnings"].append(str(exc))
        report["artifact"] = None
    return jsonify(report)


def spreadsheet_safe(value):
    # Avoid formula injection when exported CSV is opened in a spreadsheet.
    if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r")):
        if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", value):
            return "'" + value
    return value


@app.post("/api/predict")
def infer():
    df = read_csv(upload("dataset", MAX_CSV))
    model = unpack(upload("model", MAX_ARTIFACT))
    try:
        out, name = predict(model, df)
    except InputError:
        raise
    except (ValueError, FloatingPointError) as exc:
        raise InputError("Prediction failed. Check feature types and values.") from exc
    out.columns = [spreadsheet_safe(c) for c in out]
    for c in out.columns:
        out[c] = out[c].map(spreadsheet_safe)
    response = jsonify({"rows": len(out), "column": spreadsheet_safe(name), "headers": list(out.columns),
                        "preview": out.head(15).fillna("").values.tolist(), "csv": out.to_csv(index=False)})
    if response.calculate_content_length() > 3_800_000:
        raise InputError("Prediction output is too large. Split the input CSV into smaller batches.")
    return response


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
