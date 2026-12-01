"""Flask backend: serves the web page and a /api/predict endpoint."""
import warnings
import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

from features import FEATURE_NAMES, extract_features

warnings.filterwarnings("ignore")
app = Flask(__name__)
model = joblib.load("model/password_model.joblib")
LABELS = ["Weak", "Medium", "Strong"]


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    password = data.get("password", "")
    if not isinstance(password, str) or password == "":
        return jsonify({"error": "Please send a non-empty 'password' string"}), 400
    feats = extract_features(password)
    X = pd.DataFrame([feats], columns=FEATURE_NAMES)
    proba = model.predict_proba(X)[0]
    cls = int(model.predict(X)[0])
    probs = {LABELS[int(c)]: round(float(p) * 100, 1) for c, p in zip(model.classes_, proba)}
    return jsonify({
        "strength": LABELS[cls],
        "class": cls,
        "confidence": round(float(proba.max()) * 100, 1),
        "probabilities": {l: probs.get(l, 0.0) for l in LABELS},
        "features": dict(zip(FEATURE_NAMES, feats)),
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)
