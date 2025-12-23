import os
import shutil
import atexit
from flask import Flask, render_template, request, redirect, url_for, session
from werkzeug.utils import secure_filename
import joblib
from pydub import AudioSegment
from utils.feature_extraction import extract_features

# Initialize Flask app
app = Flask(__name__)
app.secret_key = "super-secret-key"

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Cleanup uploads on exit
def cleanup_uploads():
    if os.path.exists(UPLOAD_FOLDER):
        shutil.rmtree(UPLOAD_FOLDER)
        os.makedirs(UPLOAD_FOLDER, exist_ok=True)

atexit.register(cleanup_uploads)

# Config
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50MB
ALLOWED_EXTENSIONS = {"wav", "mp3"}
MAX_DURATION_SECONDS = 6 * 60

# Load model components
model = joblib.load(os.path.join(MODEL_DIR, "emotion_model.pkl"))
scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
label_encoder = joblib.load(os.path.join(MODEL_DIR, "label_encoder.pkl"))

# Helpers
def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def ensure_wav(src_path):
    ext = os.path.splitext(src_path)[1].lower()
    if ext == ".wav":
        return src_path
    wav_path = os.path.splitext(src_path)[0] + ".wav"
    audio = AudioSegment.from_file(src_path)
    audio.export(wav_path, format="wav")
    return wav_path

def get_duration_seconds(path):
    audio = AudioSegment.from_file(path)
    return len(audio) / 1000.0

# Routes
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
            session["error_message"] = "Unsupported file type. Please upload a .wav or .mp3 file."
            return redirect(url_for("index"))

        try:
            safe_filename = secure_filename(file.filename)
            raw_path = os.path.join(UPLOAD_FOLDER, safe_filename)
            file.save(raw_path)

            wav_path = ensure_wav(raw_path)
            duration_sec = get_duration_seconds(wav_path)

            if duration_sec > MAX_DURATION_SECONDS:
                session["error_message"] = f"Audio too long ({duration_sec/60:.1f} min). Max 6 min."
                os.remove(raw_path)
                if wav_path != raw_path:
                    os.remove(wav_path)
                return redirect(url_for("index"))

            features = extract_features(wav_path)
            features_scaled = scaler.transform([features])
            prediction = model.predict(features_scaled)
            emotion = label_encoder.inverse_transform(prediction)[0]

            session["emotion"] = emotion
            session["info_message"] = f"Audio length: {duration_sec:.1f} seconds."

            os.remove(raw_path)
            if wav_path != raw_path:
                os.remove(wav_path)

            return redirect(url_for("index"))

        except Exception as e:
            session["error_message"] = f"Error processing audio: {e}"
            return redirect(url_for("index"))

    emotion = session.pop("emotion", None)
    error_message = session.pop("error_message", None)
    info_message = session.pop("info_message", None)

    return render_template(
        "index.html",
        emotion=emotion,
        error_message=error_message,
        info_message=info_message
    )

# Health check route for Render
@app.route("/health")
def health():
    return "OK"

# Run app
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
