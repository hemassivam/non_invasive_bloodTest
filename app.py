import os
import json
import uuid
import numpy as np
import cv2
from flask import Flask, render_template, request, jsonify, send_from_directory
from datetime import datetime

# ── Paths anchored to this file's directory — works from any shell cwd ────────
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH   = os.path.join(BASE_DIR, "best_model.keras")
CLASSES_PATH = os.path.join(BASE_DIR, "class_names.json")
UPLOAD_DIR   = os.path.join(BASE_DIR, "static", "uploads")
HISTORY_FILE = os.path.join(BASE_DIR, "prediction_history.json")

app = Flask(__name__, template_folder=os.path.join(BASE_DIR, "templates"))
app.config["UPLOAD_FOLDER"]      = UPLOAD_DIR
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024   # 16 MB

# Sorted alphabetically — must match how the model was trained
BLOOD_GROUPS = ["A+", "A-", "AB+", "AB-", "B+", "B-", "O+", "O-"]

model       = None
class_names = BLOOD_GROUPS   # overwritten if class_names.json exists

# ── Model loader ──────────────────────────────────────────────────────────────
def load_model():
    global model, class_names
    print("\n" + "="*50)
    print(f"  MODEL PATH : {MODEL_PATH}")
    print(f"  EXISTS     : {os.path.exists(MODEL_PATH)}")

    if not os.path.exists(MODEL_PATH):
        print("  STATUS     : ❌ File not found — demo mode")
        print("="*50 + "\n")
        return

    try:
        import tensorflow as tf
        print(f"  TF VERSION : {tf.__version__}")
        model = tf.keras.models.load_model(MODEL_PATH)
        print("  STATUS     : ✅ Model loaded")

        if os.path.exists(CLASSES_PATH):
            with open(CLASSES_PATH) as f:
                mapping = json.load(f)
            class_names = [mapping[str(i)] for i in range(len(mapping))]
            print(f"  CLASSES    : {class_names}")
        else:
            print(f"  CLASSES    : using default {BLOOD_GROUPS}")

    except Exception as e:
        print(f"  STATUS     : ❌ Load failed — {e}")

    print("="*50 + "\n")

# ── Preprocessing — must exactly match training ───────────────────────────────
IMG_SIZE = 300

def preprocess(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = np.stack([img, img, img], axis=-1)
    return img.astype(np.float32)          # NO /255 — EfficientNet handles it

# ── History helpers ───────────────────────────────────────────────────────────
def load_history():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE) as f:
            return json.load(f)
    return []

def save_history(records):
    with open(HISTORY_FILE, "w") as f:
        json.dump(records, f, indent=2)

# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html", model_loaded=(model is not None))

@app.route("/history")
def history():
    return render_template("history.html")

@app.route("/api/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files["file"]
    if not file.filename:
        return jsonify({"error": "Empty filename"}), 400

    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in {".png", ".jpg", ".jpeg", ".bmp"}:
        return jsonify({"error": f"Unsupported format: {ext}"}), 400

    # Save upload
    fname     = uuid.uuid4().hex + ext
    save_path = os.path.join(UPLOAD_DIR, fname)
    file.save(save_path)

    # Preprocess
    img = preprocess(save_path)
    if img is None:
        return jsonify({"error": "Could not read image file"}), 400

    # Predict
    if model is not None:
        import tensorflow as tf
        probs    = model.predict(np.expand_dims(img, 0), verbose=0)[0].tolist()
        pred_idx = int(np.argmax(probs))
        demo     = False
    else:
        probs    = np.random.dirichlet(np.ones(len(class_names))).tolist()
        pred_idx = int(np.argmax(probs))
        demo     = True

    record = {
        "id":         uuid.uuid4().hex[:8],
        "filename":   fname,
        "original":   file.filename,
        "prediction": class_names[pred_idx],
        "timestamp":  datetime.now().strftime("%d %b %Y, %I:%M %p"),
        "demo":       demo,
    }

    records = load_history()
    records.insert(0, record)
    save_history(records[:200])

    return jsonify(record)

@app.route("/api/history")
def api_history():
    return jsonify(load_history())

@app.route("/api/history/<rid>", methods=["DELETE"])
def delete_record(rid):
    save_history([r for r in load_history() if r["id"] != rid])
    return jsonify({"ok": True})

@app.route("/api/history/clear", methods=["DELETE"])
def clear_history():
    save_history([])
    return jsonify({"ok": True})

@app.route("/static/uploads/<filename>")
def serve_upload(filename):
    return send_from_directory(UPLOAD_DIR, filename)

# ── Start ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    load_model()
    print("  Open http://localhost:5000\n")
    app.run(host="0.0.0.0", port=5000, debug=False)
