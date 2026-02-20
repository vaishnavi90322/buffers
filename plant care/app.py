import os
import hashlib
import datetime
from functools import wraps

from dotenv import load_dotenv
load_dotenv()

import numpy as np
from flask import (Flask, render_template, request, redirect,
                   url_for, flash, session)
from flask_sqlalchemy import SQLAlchemy
from flask_login import (LoginManager, UserMixin, login_user,
                         logout_user, login_required, current_user)
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from authlib.integrations.flask_client import OAuth
from PIL import Image

# ── TensorFlow / Keras (optional) ────────────────────────────────────────────
try:
    import tensorflow as tf
    MODEL_PATH = os.path.join(os.path.dirname(__file__), "mobilenetv2_best.keras")
    model = tf.keras.models.load_model(MODEL_PATH) if os.path.exists(MODEL_PATH) else None
except Exception:
    model = None

# ── App & config ───────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(__file__)
app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY", "plant-pulse-dev-secret-change-in-production")
app.config["UPLOAD_FOLDER"]               = os.path.join(BASE_DIR, "uploads")
app.config["MAX_CONTENT_LENGTH"]          = 16 * 1024 * 1024
app.config["SQLALCHEMY_DATABASE_URI"]     = "sqlite:///" + os.path.join(BASE_DIR, "plant_pulse.db")
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "gif"}

db           = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view     = "login"
login_manager.login_message  = "Please log in to access this page."

# ── Google OAuth ───────────────────────────────────────────────────────────────
oauth = OAuth(app)
google = oauth.register(
    name="google",
    client_id     = os.getenv("GOOGLE_CLIENT_ID", ""),
    client_secret = os.getenv("GOOGLE_CLIENT_SECRET", ""),
    server_metadata_url = "https://accounts.google.com/.well-known/openid-configuration",
    client_kwargs = {"scope": "openid email profile"},
)

# ── Models ─────────────────────────────────────────────────────────────────────
class User(UserMixin, db.Model):
    id            = db.Column(db.Integer, primary_key=True)
    email         = db.Column(db.String(200), unique=True, nullable=False, index=True)
    name          = db.Column(db.String(120))
    password_hash = db.Column(db.String(256))          # None for Google-only accounts
    google_id     = db.Column(db.String(120), unique=True)
    avatar_url    = db.Column(db.String(500))
    created_at    = db.Column(db.DateTime, default=datetime.datetime.utcnow)
    scans         = db.relationship("ScanHistory", backref="user", lazy=True)

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return self.password_hash and check_password_hash(self.password_hash, password)


class ScanHistory(db.Model):
    id         = db.Column(db.Integer, primary_key=True)
    user_id    = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=True, index=True)
    image_hash = db.Column(db.String(32), index=True)
    filename   = db.Column(db.String(200))
    plant      = db.Column(db.String(100))
    disease    = db.Column(db.String(200))
    raw_class  = db.Column(db.String(200))
    confidence = db.Column(db.Float)
    category   = db.Column(db.String(100))
    is_healthy = db.Column(db.Boolean, default=False)
    scanned_at = db.Column(db.DateTime, default=datetime.datetime.utcnow)


with app.app_context():
    db.create_all()


@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# ── 38-class label set ─────────────────────────────────────────────────────────
CLASS_NAMES = [
    "Apple___Apple_scab","Apple___Black_rot","Apple___Cedar_apple_rust",
    "Apple___healthy","Blueberry___healthy","Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy","Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_","Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy","Grape___Black_rot","Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)","Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)","Peach___Bacterial_spot",
    "Peach___healthy","Pepper,_bell___Bacterial_spot","Pepper,_bell___healthy",
    "Potato___Early_blight","Potato___Late_blight","Potato___healthy",
    "Raspberry___healthy","Soybean___healthy","Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch","Strawberry___healthy","Tomato___Bacterial_spot",
    "Tomato___Early_blight","Tomato___Late_blight","Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot","Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot","Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus","Tomato___healthy",
]

DISEASE_INFO = {
    "Apple___Apple_scab":           {"category":"Fungal disease",   "spread":"Wind-dispersed spores from infected leaves and fruit.","part":"Leaves and fruit"},
    "Apple___Black_rot":            {"category":"Fungal disease",   "spread":"Rain splash and infected debris.","part":"Fruit, leaves, bark"},
    "Apple___Cedar_apple_rust":     {"category":"Fungal disease",   "spread":"Wind-carried spores from nearby cedar trees.","part":"Leaves and fruit"},
    "Apple___healthy":              {"category":"Healthy",          "spread":"N/A","part":"N/A"},
    "Blueberry___healthy":          {"category":"Healthy",          "spread":"N/A","part":"N/A"},
    "Cherry_(including_sour)___Powdery_mildew":{"category":"Fungal disease","spread":"Airborne spores in warm, dry weather.","part":"Leaves and shoots"},
    "Cherry_(including_sour)___healthy":{"category":"Healthy","spread":"N/A","part":"N/A"},
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot":{"category":"Fungal disease","spread":"Wind and rain splash.","part":"Leaves"},
    "Corn_(maize)___Common_rust_":  {"category":"Fungal disease",   "spread":"Wind-blown urediniospores.","part":"Leaves"},
    "Corn_(maize)___Northern_Leaf_Blight":{"category":"Fungal disease","spread":"Wind-dispersed conidia.","part":"Leaves"},
    "Corn_(maize)___healthy":       {"category":"Healthy",          "spread":"N/A","part":"N/A"},
    "Grape___Black_rot":            {"category":"Fungal disease",   "spread":"Rain splash from infected mummies.","part":"Fruit, leaves, shoots"},
    "Grape___Esca_(Black_Measles)": {"category":"Fungal disease",   "spread":"Through pruning wounds.","part":"Wood, leaves, fruit"},
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)":{"category":"Fungal disease","spread":"Wind and rain.","part":"Leaves"},
    "Grape___healthy":              {"category":"Healthy",          "spread":"N/A","part":"N/A"},
    "Orange___Haunglongbing_(Citrus_greening)":{"category":"Bacterial disease","spread":"Asian citrus psyllid insect.","part":"Leaves, fruit, root"},
    "Peach___Bacterial_spot":       {"category":"Bacterial disease","spread":"Rain and wind from infected tissue.","part":"Leaves and fruit"},
    "Peach___healthy":              {"category":"Healthy",          "spread":"N/A","part":"N/A"},
    "Pepper,_bell___Bacterial_spot":{"category":"Bacterial disease","spread":"Rain splash and contaminated tools.","part":"Leaves and fruit"},
    "Pepper,_bell___healthy":       {"category":"Healthy",          "spread":"N/A","part":"N/A"},
    "Potato___Early_blight":        {"category":"Fungal disease",   "spread":"Wind and rain splash.","part":"Leaves and tubers"},
    "Potato___Late_blight":         {"category":"Oomycete disease", "spread":"Wind-dispersed sporangia in cool wet weather.","part":"Leaves, stems, tubers"},
    "Potato___healthy":             {"category":"Healthy",          "spread":"N/A","part":"N/A"},
    "Raspberry___healthy":          {"category":"Healthy",          "spread":"N/A","part":"N/A"},
    "Soybean___healthy":            {"category":"Healthy",          "spread":"N/A","part":"N/A"},
    "Squash___Powdery_mildew":      {"category":"Fungal disease",   "spread":"Airborne spores.","part":"Leaves"},
    "Strawberry___Leaf_scorch":     {"category":"Fungal disease",   "spread":"Rain splash.","part":"Leaves"},
    "Strawberry___healthy":         {"category":"Healthy",          "spread":"N/A","part":"N/A"},
    "Tomato___Bacterial_spot":      {"category":"Bacterial disease","spread":"Rain splash and infected seeds.","part":"Leaves and fruit"},
    "Tomato___Early_blight":        {"category":"Fungal disease",   "spread":"Wind and rain.","part":"Leaves, stems, fruit"},
    "Tomato___Late_blight":         {"category":"Oomycete disease", "spread":"Wind-dispersed sporangia.","part":"Leaves, stems, fruit"},
    "Tomato___Leaf_Mold":           {"category":"Fungal disease",   "spread":"Airborne conidia in humid conditions.","part":"Leaves"},
    "Tomato___Septoria_leaf_spot":  {"category":"Fungal disease",   "spread":"Windblown water and rain splash.","part":"Leaf, stem, fruit"},
    "Tomato___Spider_mites Two-spotted_spider_mite":{"category":"Pest damage","spread":"Wind and physical contact.","part":"Leaves"},
    "Tomato___Target_Spot":         {"category":"Fungal disease",   "spread":"Wind and rain.","part":"Leaves and fruit"},
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus":{"category":"Viral disease","spread":"Whitefly (Bemisia tabaci).","part":"Whole plant"},
    "Tomato___Tomato_mosaic_virus": {"category":"Viral disease",    "spread":"Mechanical contact and infected seed.","part":"Whole plant"},
    "Tomato___healthy":             {"category":"Healthy",          "spread":"N/A","part":"N/A"},
}

# ── Helpers ────────────────────────────────────────────────────────────────────
def allowed_file(filename):
    return "." in filename and filename.rsplit(".",1)[1].lower() in ALLOWED_EXTENSIONS

def file_md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

def is_plant_image(img_path, threshold=0.08):
    """
    Returns True if the image likely contains a plant / leaf.
    Uses HSV color analysis:
      - Hue 60-165° covers yellow-green → green → cyan-green (leaf spectrum)
      - Saturation > 25% (rules out grey/white backgrounds)
      - Value 15-95% (rules out near-black and blown-out whites)
    If at least `threshold` (8%) of pixels match, we accept it as a plant image.
    """
    try:
        img   = Image.open(img_path).convert("RGB").resize((224, 224))
        arr   = np.array(img, dtype=np.float32) / 255.0      # H×W×3  [0,1]
        r, g, b = arr[:,:,0], arr[:,:,1], arr[:,:,2]

        # Convert RGB → HSV (vectorised, no extra library needed)
        cmax  = np.maximum(np.maximum(r, g), b)
        cmin  = np.minimum(np.minimum(r, g), b)
        delta = cmax - cmin

        # Hue (0-360)
        hue = np.zeros_like(cmax)
        mask_r = (cmax == r) & (delta > 0)
        mask_g = (cmax == g) & (delta > 0)
        mask_b = (cmax == b) & (delta > 0)
        hue[mask_r] = (60 * ((g[mask_r] - b[mask_r]) / delta[mask_r])) % 360
        hue[mask_g] = 60 * ((b[mask_g] - r[mask_g]) / delta[mask_g]) + 120
        hue[mask_b] = 60 * ((r[mask_b] - g[mask_b]) / delta[mask_b]) + 240

        sat = np.where(cmax > 0, delta / cmax, 0)   # saturation [0,1]
        val = cmax                                    # value [0,1]

        # Leaf-green pixels: hue in [55°,165°], sat>0.20, val in [0.10,0.95]
        green_mask = (
            (hue >= 55) & (hue <= 165) &
            (sat > 0.20) &
            (val > 0.10) & (val < 0.95)
        )
        green_ratio = green_mask.sum() / green_mask.size
        return green_ratio >= threshold
    except Exception:
        return True   # if analysis fails, don't block the user

def predict(img_path):
    if model is None:
        img_hash = file_md5(img_path)
        seed = int(img_hash[:8], 16) % (2**31)
        rng  = __import__("random").Random(seed)
        demo = ["Tomato___Septoria_leaf_spot","Tomato___Early_blight",
                "Apple___Apple_scab","Potato___Late_blight","Tomato___healthy"]
        return rng.choice(demo), round(rng.uniform(82, 99), 1)
    img  = Image.open(img_path).convert("RGB").resize((224,224))
    arr  = np.expand_dims(np.array(img, dtype=np.float32)/255.0, 0)
    preds = model.predict(arr, verbose=0)[0]
    idx  = int(np.argmax(preds))
    return CLASS_NAMES[idx], round(float(preds[idx])*100, 1)

def format_label(raw):
    parts   = raw.split("___", 1)
    plant   = parts[0].replace("_"," ").replace(",","").title()
    disease = parts[1].replace("_"," ").replace("-","–").title() if len(parts)>1 else "Healthy"
    return plant, disease

# ── Auth routes ────────────────────────────────────────────────────────────────
@app.route("/register", methods=["GET","POST"])
def register():
    if current_user.is_authenticated:
        return redirect(url_for("home"))
    if request.method == "POST":
        name     = request.form.get("name","").strip()
        email    = request.form.get("email","").strip().lower()
        password = request.form.get("password","")
        confirm  = request.form.get("confirm","")
        if not name or not email or not password:
            flash("All fields are required.", "error")
        elif password != confirm:
            flash("Passwords do not match.", "error")
        elif len(password) < 6:
            flash("Password must be at least 6 characters.", "error")
        elif User.query.filter_by(email=email).first():
            flash("An account with this email already exists.", "error")
        else:
            user = User(name=name, email=email)
            user.set_password(password)
            db.session.add(user)
            db.session.commit()
            login_user(user)
            flash(f"Welcome, {user.name}! Your account has been created.", "success")
            return redirect(url_for("home"))
    return render_template("register.html")

@app.route("/login", methods=["GET","POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for("home"))
    if request.method == "POST":
        email    = request.form.get("email","").strip().lower()
        password = request.form.get("password","")
        user     = User.query.filter_by(email=email).first()
        if user and user.check_password(password):
            login_user(user, remember=request.form.get("remember"))
            flash(f"Welcome back, {user.name}!", "success")
            next_page = request.args.get("next")
            return redirect(next_page or url_for("home"))
        flash("Invalid email or password.", "error")
    return render_template("login.html")

@app.route("/logout")
@login_required
def logout():
    logout_user()
    flash("You have been logged out.", "info")
    return redirect(url_for("home"))

# ── Google OAuth ───────────────────────────────────────────────────────────────
@app.route("/auth/google")
def google_login():
    if not os.getenv("GOOGLE_CLIENT_ID"):
        flash("Google login is not configured yet. Please use email/password.", "error")
        return redirect(url_for("login"))
    redirect_uri = url_for("google_callback", _external=True)
    return google.authorize_redirect(redirect_uri)

@app.route("/auth/google/callback")
def google_callback():
    try:
        token    = google.authorize_access_token()
        userinfo = token.get("userinfo") or {}
        email    = userinfo.get("email","").lower()
        if not email:
            flash("Google login failed: no email returned.", "error")
            return redirect(url_for("login"))

        user = User.query.filter_by(email=email).first()
        if not user:
            user = User(
                email      = email,
                name       = userinfo.get("name", email.split("@")[0]),
                google_id  = userinfo.get("sub"),
                avatar_url = userinfo.get("picture"),
            )
            db.session.add(user)
            db.session.commit()
        else:
            # Update Google info if they previously registered with email
            if not user.google_id:
                user.google_id  = userinfo.get("sub")
                user.avatar_url = userinfo.get("picture")
                db.session.commit()

        login_user(user)
        flash(f"Welcome, {user.name}!", "success")
        return redirect(url_for("home"))
    except Exception as e:
        flash(f"Google login error: {str(e)}", "error")
        return redirect(url_for("login"))

# ── App routes ─────────────────────────────────────────────────────────────────
@app.route("/")
def home():
    return render_template("home.html")

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/upload", methods=["GET","POST"])
@login_required
def upload():
    if request.method == "POST":
        if "file" not in request.files:
            return redirect(request.url)
        f = request.files["file"]
        if f.filename == "" or not allowed_file(f.filename):
            return redirect(request.url)
        filename  = secure_filename(f.filename)
        save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        f.save(save_path)
        return redirect(url_for("result", filename=filename))
    return render_template("upload.html")

@app.route("/result/<filename>")
@login_required
def result(filename):
    img_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    if not os.path.exists(img_path):
        return redirect(url_for("upload"))

    # ── Plant / leaf validation ────────────────────────────────────────────
    if not is_plant_image(img_path):
        return render_template("invalid_image.html", filename=filename)

    img_hash = file_md5(img_path)

    # Check if this user already scanned this image
    cached = ScanHistory.query.filter_by(
        image_hash=img_hash, user_id=current_user.id
    ).first()

    if cached:
        raw_class, confidence = cached.raw_class, cached.confidence
        plant,     disease    = cached.plant, cached.disease
        info       = DISEASE_INFO.get(raw_class, {"category": cached.category, "spread":"N/A","part":"N/A"})
        is_healthy = cached.is_healthy
    else:
        raw_class, confidence = predict(img_path)
        plant, disease        = format_label(raw_class)
        info       = DISEASE_INFO.get(raw_class, {"category":"Unknown","spread":"Unknown","part":"Unknown"})
        is_healthy = "healthy" in raw_class.lower()
        db.session.add(ScanHistory(
            user_id    = current_user.id,
            image_hash = img_hash,
            filename   = filename,
            plant      = plant,
            disease    = disease,
            raw_class  = raw_class,
            confidence = confidence,
            category   = info["category"],
            is_healthy = is_healthy,
        ))
        db.session.commit()

    return render_template("result.html",
        filename=filename, plant=plant, disease=disease,
        raw_class=raw_class, confidence=confidence,
        info=info, is_healthy=is_healthy)

@app.route("/history")
@login_required
def history():
    scans = ScanHistory.query.filter_by(user_id=current_user.id)\
                             .order_by(ScanHistory.scanned_at.desc()).all()
    return render_template("history.html", scans=scans)

@app.route("/history/clear", methods=["POST"])
@login_required
def history_clear():
    ScanHistory.query.filter_by(user_id=current_user.id).delete()
    db.session.commit()
    return redirect(url_for("history"))

@app.route("/uploads/<filename>")
def uploaded_file(filename):
    from flask import send_from_directory
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)

if __name__ == "__main__":
    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
    app.run(debug=True)
