from flask import Flask, render_template, request, jsonify
import os
import uuid
import joblib
import numpy as np
from utils.extract_mfcc import extract_mfcc_features

# --- Config ---
MODEL_PATH = os.path.join("models", "lightgbm_model.pkl")
UPLOAD_DIR = os.path.join("uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Sentences to read (you can edit these)
PROMPTS = [
    "The quick brown fox jumps over the lazy dog.",
    "She sells seashells by the seashore.",
    "A swift breeze blew, stirring the silent sea.",
    "Pack my box with five dozen liquor jugs.",
]

app = Flask(__name__)

# Load model once at startup
try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    model = None
    print(f"[WARN] Could not load model at {MODEL_PATH}: {e}")

@app.route("/")
def index():
    return render_template("index.html", prompts=PROMPTS)

@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"ok": False, "error": "Model not loaded. Place models/lightgbm_model.pkl"}), 500

    if "audio" not in request.files:
        return jsonify({"ok": False, "error": "No audio file uploaded with key 'audio'"}), 400

    # Save incoming audio to a temp WAV file
    f = request.files["audio"]
    fname = f"{uuid.uuid4().hex}.wav"
    fpath = os.path.join(UPLOAD_DIR, fname)
    f.save(fpath)

    try:
        # Extract features (13 MFCC mean + 13 MFCC std) with 16k resample
        feat = extract_mfcc_features(fpath)  # shape (26,)
        feat = feat.reshape(1, -1)

        # Predict probability (for binary classifier using predict_proba)
        if hasattr(model, "predict_proba"):
            prob = float(model.predict_proba(feat)[0][1])
        else:
            # Fallback: use decision_function or predict as proxy
            try:
                score = float(model.decision_function(feat)[0])
                # map score to 0..1 via logistic approximation
                prob = 1.0 / (1.0 + np.exp(-score))
            except Exception:
                pred = int(model.predict(feat)[0])
                prob = 0.5 if pred == 1 else 0.0

        pred_label = "Speech Impairment Detected" if prob >= 0.5 else "No Speech Impairment"
        return jsonify({"ok": True, "label": pred_label, "probability": round(prob * 100.0, 2)})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500
    finally:
        # Optional: clean up temp file (comment this out if you want to keep uploads)
        try:
            os.remove(fpath)
        except Exception:
            pass

if __name__ == "__main__":
    # Set host='0.0.0.0' if running in a container / LAN
    app.run(debug=True, port=5000)
