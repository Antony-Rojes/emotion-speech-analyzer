import os
import shutil
import atexit
from flask import Flask, render_template, request, redirect, url_for, session
from werkzeug.utils import secure_filename
import joblib
from pydub import AudioSegment
from utils.feature_extraction import extract_features, FEATURE_VERSION
app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "dev-secret-key")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
def cleanup_uploads():
    if os.path.exists(UPLOAD_FOLDER):
        shutil.rmtree(UPLOAD_FOLDER)
        os.makedirs(UPLOAD_FOLDER, exist_ok=True)
atexit.register(cleanup_uploads)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50MB
ALLOWED_EXTENSIONS = {"wav", "mp3"}
MAX_DURATION_SECONDS = 6 * 60  # 6 minutes
def load_model_components():
    version_file = os.path.join(MODEL_DIR, "feature_version.txt")
    if not os.path.exists(version_file):
        raise RuntimeError(
            "feature_version.txt not found. Retrain the model correctly."
        )
    with open(version_file, "r") as f:
        trained_version = f.read().strip()
    if trained_version != FEATURE_VERSION:
        raise RuntimeError(
            f"Feature version mismatch! "
            f"Model trained with '{trained_version}' "
            f"but app uses '{FEATURE_VERSION}'"
        )
    model = joblib.load(os.path.join(MODEL_DIR, "emotion_model.pkl"))
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
    label_encoder = joblib.load(os.path.join(MODEL_DIR, "label_encoder.pkl"))
    return model, scaler, label_encoder
model, scaler, label_encoder = load_model_components()
def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
def ensure_wav(src_path):
    if src_path.lower().endswith(".wav"):
        return src_path
    wav_path = os.path.splitext(src_path)[0] + ".wav"
    audio = AudioSegment.from_file(src_path)
    audio.export(wav_path, format="wav")
    return wav_path
def get_duration_seconds(path):
    audio = AudioSegment.from_file(path)
    return len(audio) / 1000.0
@app.route("/")
def intro():
    return render_template("intro.html")
@app.route("/app", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files.get("audio")
        if not file or file.filename == "":
            session["error_message"] = "Please select an audio file."
            return redirect(url_for("index"))
        if not allowed_file(file.filename):
            session["error_message"] = "Only .wav or .mp3 files are allowed."
            return redirect(url_for("index"))
        try:
            filename = secure_filename(file.filename)
            raw_path = os.path.join(UPLOAD_FOLDER, filename)
            file.save(raw_path)
            wav_path = ensure_wav(raw_path)
            duration = get_duration_seconds(wav_path)
            if duration > MAX_DURATION_SECONDS:
                session["error_message"] = "Audio too long. Max 6 minutes allowed."
                os.remove(raw_path)
                if wav_path != raw_path:
                    os.remove(wav_path)
                return redirect(url_for("index"))
            features = extract_features(wav_path)
            features_scaled = scaler.transform([features])
            prediction = model.predict(features_scaled)
            emotion = label_encoder.inverse_transform(prediction)[0]
            session["emotion"] = emotion
            session["info_message"] = f"Audio length: {duration:.1f} seconds."
            os.remove(raw_path)
            if wav_path != raw_path:
                os.remove(wav_path)
            return redirect(url_for("index"))
        except Exception as e:
            session["error_message"] = f"Processing error: {e}"
            return redirect(url_for("index"))
    return render_template(
        "index.html",
        emotion=session.pop("emotion", None),
        error_message=session.pop("error_message", None),
        info_message=session.pop("info_message", None),
    )
@app.route("/health")
def health():
    return "OK"
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
