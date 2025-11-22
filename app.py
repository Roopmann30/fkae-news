from flask import Flask, render_template, request
import joblib
import os

from fake_news_ml import FakeNewsDetector

app = Flask(__name__)

MODEL_PATH = "best_model.joblib"
VEC_PATH = "vectorizer.joblib"

model = None
vectorizer = None
detector = None


def load_or_init_model():
    global model, vectorizer, detector

    if os.path.exists(MODEL_PATH) and os.path.exists(VEC_PATH):
        print("[INFO] Loading existing model and vectorizer...")
        model = joblib.load(MODEL_PATH)
        vectorizer = joblib.load(VEC_PATH)
    else:
        # If model not found, you can either:
        # 1. Train automatically (if CSV exists), or
        # 2. Show error in UI.
        print("[WARNING] Model files not found. Please run training script first.")
        model = None
        vectorizer = None

    # we only need detector for text cleaning
    detector = FakeNewsDetector(csv_path="dummy.csv")  # csv_path unused here


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", prediction=None, confidence=None, raw_text="")


@app.route("/predict", methods=["POST"])
def predict():
    global model, vectorizer, detector

    if model is None or vectorizer is None or detector is None:
        return render_template(
            "index.html",
            prediction="ERROR: Model not loaded. Train the model first.",
            confidence=None,
            raw_text=request.form.get("news_text", ""),
        )

    text = request.form.get("news_text", "").strip()
    if text == "":
        return render_template(
            "index.html",
            prediction="Please enter some news text.",
            confidence=None,
            raw_text="",
        )

    cleaned = detector.clean_text(text)
    vec = vectorizer.transform([cleaned])
    pred_label = model.predict(vec)[0]

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(vec)[0]
        # Assume binary classification, take max probability
        confidence = float(proba.max()) * 100.0
    else:
        confidence = None

    # Map label for nicer display if you use 0/1
    display_label = str(pred_label).upper()

    return render_template(
        "index.html",
        prediction=display_label,
        confidence=confidence,
        raw_text=text,
    )


if __name__ == "__main__":
    load_or_init_model()
    app.run(debug=True)
