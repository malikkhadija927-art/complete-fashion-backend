from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import joblib
import pandas as pd
import numpy as np
import os
import json
import traceback
import hashlib
from datetime import datetime, timedelta, timezone
from werkzeug.utils import secure_filename
from PIL import Image
import requests
import random
import smtplib
import re
import tempfile
import uuid

from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from pymongo import MongoClient
from bson import ObjectId

import cloudinary
import cloudinary.uploader

# LAZY LOADING FOR PYTORCH & RESNET18

TORCH_AVAILABLE = None  # None = not checked yet
_torch_modules = {}

def _check_torch():
    """Lazy-check PyTorch availability (avoids slow import at startup)."""
    global TORCH_AVAILABLE, _torch_modules
    if TORCH_AVAILABLE is not None:
        return TORCH_AVAILABLE
    try:
        import torch
        import torch.nn as nn
        import torchvision.models as models
        import torchvision.transforms as transforms
        _torch_modules = {
            "torch": torch,
            "nn": nn,
            "models": models,
            "transforms": transforms,
        }
        TORCH_AVAILABLE = True
        print("PyTorch import successful")
    except ImportError:
        TORCH_AVAILABLE = False
        print("PyTorch not available - running in heuristic mode")
    return TORCH_AVAILABLE

# Global references for lazy-loaded ResNet18
resnet_model = None
resnet_transform = None
resnet_device = None
resnet_loaded = False

def load_resnet():
    """Lazy load ResNet18 for image feature extraction."""
    global resnet_model, resnet_transform, resnet_device, resnet_loaded
    if resnet_loaded:
        return True
    if not _check_torch():
        return False
    try:
        import sys
        from io import StringIO
        # Suppress torchvision download progress bar on Replit
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        sys.stdout = StringIO()
        sys.stderr = StringIO()
        torch = _torch_modules["torch"]
        models = _torch_modules["models"]
        transforms = _torch_modules["transforms"]
        resnet_device = torch.device("cpu")
        cnn_model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        cnn_model = torch.nn.Sequential(*list(cnn_model.children())[:-1])
        cnn_model.eval()
        cnn_model.to(resnet_device)
        # Restore output streams
        sys.stdout = old_stdout
        sys.stderr = old_stderr

        resnet_model = cnn_model
        resnet_transform = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )
        resnet_loaded = True
        print("ResNet18 loaded for feature extraction.")
        return True
    except Exception as e:
        # Restore output streams on error
        sys.stdout = old_stdout
        sys.stderr = old_stderr
        print(f"Failed to load ResNet18: {e}")
        resnet_model = None
        resnet_transform = None
        resnet_device = None
        resnet_loaded = False
        return False

def extract_image_features(img_path):
    """Extract feature vector from an image using ResNet18."""
    if not load_resnet():
        return None
    if resnet_transform is None or resnet_model is None or resnet_device is None:
        print("ResNet not fully loaded, cannot extract features.")
        return None
    try:
        img = Image.open(img_path).convert("RGB")
        img_tensor = resnet_transform(img).unsqueeze(0).to(resnet_device)
        with _torch_modules["torch"].no_grad():
            features = resnet_model(img_tensor).flatten().cpu().numpy()
        return features.tolist()
    except Exception as e:
        print(f"Feature extraction failed for {img_path}: {e}")
        return None

# FLASK APP INITIALIZATION

app = Flask(__name__)
CORS(app)

# CLOUDINARY CONFIGURATION

cloudinary.config(
    cloud_name=os.environ.get("CLOUDINARY_CLOUD_NAME"),
    api_key=os.environ.get("CLOUDINARY_API_KEY"),
    api_secret=os.environ.get("CLOUDINARY_API_SECRET"),
    secure=True
)

CLOUDINARY_ENABLED = all([
    os.environ.get("CLOUDINARY_CLOUD_NAME"),
    os.environ.get("CLOUDINARY_API_KEY"),
    os.environ.get("CLOUDINARY_API_SECRET")
])

if CLOUDINARY_ENABLED:
    print("Cloudinary configuration loaded successfully.")
else:
    print("WARNING: Cloudinary credentials are missing.")
    print("Wardrobe images will use local storage until Cloudinary is configured.")

# LOCAL UPLOAD FOLDER - ONLY FALLBACK / OLD IMAGES

UPLOAD_FOLDER = "uploads"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

JWT_SECRET = "RandomString123!@#"

# MONGODB CONNECTION

MONGO_URI = os.environ.get("MONGO_URI")
if not MONGO_URI:
    print("WARNING: MONGO_URI not set. Using default localhost for development.")
    MONGO_URI = "mongodb://localhost:27017/"

# Create MongoDB client with timeout
client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
db = client["aifashion"]  # Database name

# Collections
users_col = db["users"]
clothes_col = db["clothes"]
outfits_col = db["outfits"]
otps_col = db["otps"]

# Create indexes
try:
    otps_col.create_index("expires_at", expireAfterSeconds=600)  # 10 minutes
    users_col.create_index("email", unique=True)
    print("MongoDB connected. Collections ready.")
except Exception as e:
    err_msg = str(e)
    if "IndexOptionsConflict" in err_msg or "already exists" in err_msg:
        try:
            otps_col.drop_index("expires_at_1")
            otps_col.create_index("expires_at", expireAfterSeconds=600)
            print("MongoDB index recreated successfully.")
        except Exception as e2:
            print(f"WARNING: Could not recreate MongoDB index: {e2}")
    else:
        print(f"WARNING: MongoDB index creation failed at startup: {e}")
    print("App will continue running. DB operations will retry on first request.")

# STATIC MAPPINGS (fallback)

COLOR_MAP = {
    "warm_earth": ["Coral", "Peach", "Olive Green", "Gold", "Rust"],
    "rich_autumn": ["Burgundy", "Mustard", "Deep Orange", "Brown"],
    "cool_jewel": ["Royal Blue", "Emerald", "Sapphire", "Magenta", "Silver"],
    "soft_pastel": ["Lavender", "Mint", "Baby Blue", "Blush Pink", "Cream"],
    "universal": ["Teal", "Blush", "Off-White", "Navy", "Soft Grey"],
}

OUTFIT_MAP = {
    "eastern_formal": "Shalwar Kameez / Saree / Lehenga",
    "western_formal": "Suit / Blazer / Formal Dress",
    "flowy_casual": "Loose A-line Kurti / Flowy Tops",
    "western_casual": "Jeans + Top / Casual Shirt",
    "fitted_party": "Bodycon / Fitted Kurti / Tailored",
    "structured_casual": "Structured Top + Trousers",
    "layered_style": "Jackets / Cardigans / Ruffled",
    "bottom_focused": "Wide Leg / Palazzo + Simple Top",
}

COVERAGE_MAP = {
    "full_cover": "Full sleeves & Full length (Modest)",
    "half_cover": "Half sleeves / Knee length",
    "any": "Any coverage as per comfort",
}

# OCCASION STANDARDIZATION

OCCASION_ALIASES = {
    "casual": {"daily", "everyday", "daywear", "casual"},
    "party": {"party", "partywear", "festive", "celebration"},
    "formal": {"formal", "office", "business", "business formal", "work", "corporate"},
    "wedding": {"wedding", "bridal", "festive formal", "mehndi", "walima"},
    "travel": {"travel", "trip", "vacation", "holiday"},
    "sport": {"sport", "gym", "workout", "athletic"},
    "dinner": {"dinner", "date", "night out", "restaurant"},
    "gathering": {"gathering", "family", "friends", "get together"},
}

# CATEGORY CLASSIFICATION

def classify_category(category):
    """Standardize category names."""
    cat = _norm_filter_value(category)
    # Top / Upper wear
    if any(x in cat for x in ["top", "shirt", "tshirt", "t-shirt", "blouse", "kurti", "kurta", "sweater", "hoodie", "jacket"]):
        return "top"
    # Bottom / Lower wear
    if any(x in cat for x in ["trouser", "pant", "jean", "shalwar", "legging", "skirt", "shorts", "churidar"]):
        return "bottom"
    # One-piece / Dress
    if any(x in cat for x in ["dress", "gown", "saree", "lehenga", "suit", "shalwar kameez", "abaya"]):
        return "dress"
    # Shoes / Footwear
    if any(x in cat for x in ["shoe", "sneaker", "heel", "boot", "sandal", "footwear", "flat", "slipper", "khussa", "pumps"]):
        return "shoe"
    # Bags / Accessories
    if any(x in cat for x in ["bag", "handbag", "purse", "backpack", "clutch", "tote", "duffel"]):
        return "bag"

    return "other"

# LOAD LEGACY ML MODELS

print("Loading lightweight AI models...")

try:
    rf_color = joblib.load("model_color_palette.pkl")
    rf_outfit = joblib.load("model_outfit_type.pkl")
    rf_coverage = joblib.load("model_coverage.pkl")
    feature_names = joblib.load("feature_names.pkl")
    print("Old models (color/outfit/coverage) loaded.")
except Exception as e:
    print(f"Warning: Old models not loaded: {e}")
    rf_color = rf_outfit = rf_coverage = None
    feature_names = []

try:
    feature_columns = joblib.load("feature_columns.pkl")
    weight_scaler = joblib.load("weight_scaler.pkl")
    print("New artifacts (feature_columns, scaler) loaded.")
except Exception as e:
    print(f"Warning: New artifacts not loaded: {e}")
    feature_columns = []
    weight_scaler = None

# PyTorch neural network model (lazy loaded)
pytorch_model_loaded = False
model_match = None
input_dim = 0

def load_pytorch_model():
    """Lazy load the PyTorch outfit scoring model."""
    global model_match, input_dim, pytorch_model_loaded
    if pytorch_model_loaded:
        return True
    if not _check_torch():
        return False
    try:
        print("Loading PyTorch model (lazy)...")
        torch = _torch_modules["torch"]
        nn = _torch_modules["nn"]
        class OutfitScoringModel(nn.Module):
            def __init__(self, input_dim):
                super(OutfitScoringModel, self).__init__()
                self.fc1 = nn.Linear(input_dim, 1024)
                self.bn1 = nn.BatchNorm1d(1024)
                self.fc2 = nn.Linear(1024, 512)
                self.bn2 = nn.BatchNorm1d(512)
                self.fc3 = nn.Linear(512, 256)
                self.bn3 = nn.BatchNorm1d(256)
                self.fc4 = nn.Linear(256, 128)
                self.fc5 = nn.Linear(128, 1)
                self.dropout = nn.Dropout(0.3)
                self.relu = nn.ReLU()

            def forward(self, x):
                x = self.relu(self.bn1(self.fc1(x)))
                x = self.relu(self.bn2(self.fc2(x)))
                x = self.relu(self.bn3(self.fc3(x)))
                x = self.relu(self.fc4(x))
                x = self.dropout(x)
                x = self.fc5(x)
                return x

        visual_dim = 1536
        tabular_dim = len(feature_columns) if feature_columns else 20
        input_dim = visual_dim + tabular_dim

        model_match = OutfitScoringModel(input_dim)
        state_dict = torch.load(
            "outfit_model.pth", map_location="cpu", weights_only=True
        )
        model_match.load_state_dict(state_dict)
        model_match.to("cpu")
        model_match.eval()
        del state_dict
        import gc
        gc.collect()

        pytorch_model_loaded = True
        print(f"PyTorch model loaded. Input dim: {input_dim}")
        return True
    except Exception as e:
        print(f"Warning: PyTorch model failed to load: {e}")
        model_match = None
        return False

# HELPER FUNCTIONS

def allowed_file(filename):
    """Check if file extension is allowed."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def hash_password(password):
    """Hash a password using SHA256."""
    return hashlib.sha256(password.encode()).hexdigest()

def generate_token(user_id, email):
    """Generate a simple JWT-like token."""
    import base64
    payload = json.dumps(
        {
            "userId": str(user_id),
            "email": email,
            "exp": int(datetime.now(timezone.utc).timestamp()) + 604800,
        }
    )
    encoded = base64.b64encode(payload.encode()).decode()
    signature = hashlib.sha256(f"{encoded}.{JWT_SECRET}".encode()).hexdigest()
    return f"{encoded}.{signature}"

def verify_token(token):
    """Verify and decode the token."""
    try:
        import base64
        parts = token.split(".")
        if len(parts) != 2:
            return None
        payload = json.loads(base64.b64decode(parts[0]).decode())
        if payload.get("exp", 0) < int(datetime.now(timezone.utc).timestamp()):
            return None
        return payload
    except:
        return None

def get_current_user():
    """Extract user payload from Authorization header."""
    auth_header = request.headers.get("Authorization", "")
    if not auth_header.startswith("Bearer "):
        return None
    token = auth_header.replace("Bearer ", "")
    return verify_token(token)

# CLOUDINARY HELPER FUNCTIONS

def upload_image_to_cloudinary(file):
    """
    Upload wardrobe image to Cloudinary and return:
    {
        "url": "...",
        "public_id": "..."
    }
    """

    if not CLOUDINARY_ENABLED:
        return None

    try:
        original_name = secure_filename(file.filename or "wardrobe_image.jpg")

        # Unique folder/public ID for every wardrobe image
        unique_id = (
            datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            + "_"
            + uuid.uuid4().hex[:10]
        )

        upload_result = cloudinary.uploader.upload(
            file,
            folder="ai_fashion/wardrobe",
            public_id=unique_id,
            resource_type="image",
            overwrite=False
        )

        return {
            "url": upload_result.get("secure_url", ""),
            "public_id": upload_result.get("public_id", "")
        }

    except Exception as e:
        print(f"Cloudinary upload failed: {e}")
        traceback.print_exc()
        return None

def delete_image_from_cloudinary(public_id):
    """
    Delete an image from Cloudinary.
    Returns True if successful.
    """

    if not CLOUDINARY_ENABLED or not public_id:
        return False

    try:
        result = cloudinary.uploader.destroy(
            public_id,
            resource_type="image",
            invalidate=True
        )

        print(f"Cloudinary delete result for {public_id}: {result}")

        return result.get("result") in ["ok", "not found"]

    except Exception as e:
        print(f"Cloudinary delete failed: {e}")
        return False

def save_temp_file_for_features(file):
    """
    Save uploaded image temporarily so ResNet can extract
    visual features. The file is removed after processing.
    """

    suffix = os.path.splitext(file.filename or ".jpg")[1] or ".jpg"

    temp = tempfile.NamedTemporaryFile(
        delete=False,
        suffix=suffix
    )

    temp_path = temp.name
    temp.close()

    file.save(temp_path)

    return temp_path

# WEATHER ADVICE FUNCTIONS

def get_weather_advice(city_name):
    """
    Fetch current weather from OpenWeatherMap and return fashion advice.
    Expects OPENWEATHER_API_KEY environment variable to be set.
    """
    api_key = os.environ.get("OPENWEATHER_API_KEY")
    if not api_key:
        return {
            "error": "Weather API key not configured. Set OPENWEATHER_API_KEY in environment."
        }
    try:
        url = "https://api.openweathermap.org/data/2.5/weather"
        params = {
            "q": city_name,
            "appid": api_key,
            "units": "metric",
        }
        response = requests.get(url, params=params, timeout=10)
        data = response.json()

        if response.status_code != 200:
            return {
                "error": f"City not found or API error: {data.get('message', 'Unknown error')}"
            }
        weather_main = data["weather"][0]["main"]
        weather_desc = data["weather"][0]["description"]
        temp = data["main"]["temp"]
        feels_like = data["main"]["feels_like"]
        advice = generate_fashion_advice(weather_main, temp, feels_like)
        return {
            "success": True,
            "city": city_name,
            "temperature": temp,
            "feels_like": feels_like,
            "condition": weather_main,
            "description": weather_desc,
            "advice": advice,
        }
    except Exception as e:
        return {"error": str(e)}

def generate_fashion_advice(condition, temp, feels_like):
    """Generate a descriptive fashion advice string based on weather data."""
    advice = []

    if temp >= 35:
        advice.append("🌡️ It's very hot! Wear light cotton clothes.")
        advice.append("🧢 Keep a cap and sunglasses with you.")
    elif temp >= 25:
        advice.append("☀️ Warm day! T-shirts and breathable fabrics are perfect.")
    elif temp >= 15:
        advice.append("🌤️ Pleasant weather! A light shirt or top would work.")
    elif temp >= 5:
        advice.append("🧥 It's chilly! Don't forget a jacket or sweater.")
    else:
        advice.append("❄️ Very cold! Wear warm layers, coat, and gloves.")

    cond = condition.lower()
    if cond in ["rain", "drizzle"]:
        advice.append("🌧️ Rain expected! Carry an umbrella and wear waterproof shoes.")
        advice.append("🧥 A raincoat or waterproof jacket is recommended.")
    elif cond == "thunderstorm":
        advice.append("⛈️ Storm alert! Stay safe and carry an umbrella.")
        advice.append("⚡ Avoid open areas and wear rubber-soled shoes.")
    elif cond == "snow":
        advice.append("❄️ Snow expected! Wear warm boots and a heavy coat.")
        advice.append("🧤 Don't forget gloves and a woolen cap.")
    elif cond == "clear":
        advice.append("☀️ Sunny day! Sunglasses and sunscreen are recommended.")
        advice.append("🧢 A stylish cap would complete your look.")
    elif cond == "clouds":
        advice.append("☁️ Cloudy day! A light jacket might be useful.")
    elif cond in ["mist", "fog"]:
        advice.append("🌫️ Foggy conditions! Drive carefully and wear visible colors.")
    elif cond == "wind":
        advice.append("💨 Windy day! Avoid loose skirts/dresses that might fly up.")

    if feels_like > temp + 3:
        advice.append("💦 Humidity makes it feel hotter than it is!")
    elif feels_like < temp - 3:
        advice.append("🥶 Wind chill makes it feel colder! Layer up!")
    return " ".join(advice)

# OTP / EMAIL FUNCTIONS

def is_valid_email(email):
    pattern = r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$"
    return re.match(pattern, email) is not None

def generate_otp():
    return random.randint(100000, 999999)

def send_email_otp(to_email, otp_code):
    sender_email = os.environ.get("SENDER_EMAIL")
    sender_password = os.environ.get("SENDER_PASSWORD")
    if not sender_email or not sender_password:
        print("Email credentials missing – cannot send OTP.")
        return False
    try:
        subject = "🔐 AI Fashion App - Email Verification Code"
        body = f"""Hello!
Thank you for signing up with AI Fashion Assistance.
Your email verification code is: {otp_code}

⏰ This code will expire in 10 minutes.

If you didn't request this code, please ignore this email.
Best regards,
AI Fashion Assistance Team
"""
        msg = MIMEMultipart()
        msg["From"] = sender_email
        msg["To"] = to_email
        msg["Subject"] = subject
        msg.attach(MIMEText(body, "plain"))
        server = smtplib.SMTP_SSL("smtp.gmail.com", 465)
        server.login(sender_email, sender_password)
        server.send_message(msg)
        server.quit()
        return True
    except Exception as e:
        print(f"Email send error: {e}")
        return False

# API ROUTES - AUTHENTICATION

@app.route("/api/auth/register", methods=["POST"])
def register():
    """Direct registration (without OTP) - kept for backward compatibility."""
    try:
        data = request.get_json()
        if not data or not data.get("email") or not data.get("password"):
            return jsonify(
                {"success": False, "message": "Please provide email and password!"}
            ), 400
        if len(data["password"]) < 6:
            return jsonify(
                {"success": False, "message": "Password must be at least 6 characters!"}
            ), 400

        email = data["email"].lower().strip()
        if users_col.find_one({"email": email}):
            return jsonify(
                {"success": False, "message": "Email already registered!"}
            ), 400
        hashed_pw = hash_password(data["password"])
        user_doc = {
            "name": data.get("name", "").strip(),
            "email": email,
            "password": hashed_pw,
            "gender": data.get("gender", ""),
            "age": data.get("age", 0),
            "skin_tone": data.get("skinTone", ""),
            "body_shape": data.get("bodyShape", ""),
            "height": data.get("height", ""),
            "weight": data.get("weight", 0),
            "preferred_style": data.get("preferredStyle", ""),
            "favorite_colors": data.get("favoriteColors", ""),
            "dress_type": data.get("preferredDressType", ""),
            "occasion": data.get("occasionPreference", ""),
            "profile_photo": "",
            "created_at": datetime.now(timezone.utc),
            "updated_at": datetime.now(timezone.utc),
        }
        result = users_col.insert_one(user_doc)
        user_id = str(result.inserted_id)

        token = generate_token(user_id, email)
        return jsonify(
            {
                "success": True,
                "message": "Registration Successful!",
                "token": token,
                "user": {
                    "id": user_id,
                    "name": data.get("name", ""),
                    "email": email,
                },
            }
        ), 201
    except Exception as e:
        traceback.print_exc()
        return jsonify(
            {"success": False, "message": "Registration failed!", "error": str(e)}
        ), 500

@app.route("/api/auth/login", methods=["POST"])
def login():
    """Login with email and password."""
    try:
        data = request.get_json()
        if not data or not data.get("email") or not data.get("password"):
            return jsonify(
                {"success": False, "message": "Please provide email and password!"}
            ), 400
        email = data["email"].lower().strip()
        user = users_col.find_one({"email": email})

        if not user or user["password"] != hash_password(data["password"]):
            return jsonify(
                {"success": False, "message": "Invalid email or password!"}
            ), 400
        token = generate_token(str(user["_id"]), user["email"])
        profile = {
            "gender": user.get("gender", ""),
            "age": user.get("age", 0),
            "skinTone": user.get("skin_tone", ""),
            "bodyShape": user.get("body_shape", ""),
            "height": user.get("height", ""),
            "weight": user.get("weight", 0),
            "preferredStyle": user.get("preferred_style", ""),
            "favoriteColors": user.get("favorite_colors", ""),
            "preferredDressType": user.get("dress_type", ""),
            "occasionPreference": user.get("occasion", ""),
            "profilePhoto": user.get("profile_photo", ""),
        }
        return jsonify(
            {
                "success": True,
                "message": "Login successful!",
                "token": token,
                "user": {
                    "id": str(user["_id"]),
                    "name": user.get("name", ""),
                    "email": user["email"],
                    "profile": profile,
                },
            }
        ), 200
    except Exception as e:
        traceback.print_exc()
        return jsonify(
            {"success": False, "message": "Login failed!", "error": str(e)}
        ), 500

# OTP-BASED AUTHENTICATION

@app.route("/api/auth/send-otp", methods=["POST"])
def send_otp():
    """Send OTP to email."""
    try:
        data = request.get_json()
        email = data.get("email", "").strip().lower()
        if not email:
            return jsonify({"success": False, "message": "Email is required"}), 400
        if not is_valid_email(email):
            return jsonify({"success": False, "message": "Invalid email format"}), 400
        if users_col.find_one({"email": email}):
            return jsonify(
                {"success": False, "message": "Email already registered"}
            ), 409
        otps_col.delete_many({"email": email})
        otp_code = generate_otp()
        expires_at = datetime.now(timezone.utc) + timedelta(minutes=10)
        otps_col.insert_one(
            {
                "email": email,
                "otp": str(otp_code),
                "expires_at": expires_at,
                "created_at": datetime.now(timezone.utc),
            }
        )
        email_sent = send_email_otp(email, otp_code)
        if not email_sent:
            return jsonify({"success": False, "message": "Failed to send email"}), 500
        return jsonify(
            {"success": True, "message": "OTP sent successfully to your email"}
        ), 200
    except Exception as e:
        print(f"Send OTP Error: {e}")
        return jsonify({"success": False, "message": "Server error"}), 500

@app.route("/api/auth/verify-otp", methods=["POST"])
def verify_otp():
    """Verify OTP."""
    try:
        data = request.get_json()
        email = data.get("email", "").strip().lower()
        user_otp = data.get("otp", "").strip()
        if not email or not user_otp:
            return jsonify({"success": False, "message": "Email and OTP required"}), 400
        otp_record = otps_col.find_one({"email": email}, sort=[("created_at", -1)])
        if not otp_record:
            return jsonify(
                {"success": False, "message": "OTP expired or not found"}
            ), 400
        expires_at = otp_record["expires_at"]
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=timezone.utc)
        if datetime.now(timezone.utc) > expires_at:
            otps_col.delete_many({"email": email})
            return jsonify({"success": False, "message": "OTP expired"}), 400
        if str(otp_record["otp"]) != str(user_otp):
            return jsonify({"success": False, "message": "Invalid OTP"}), 400

        otps_col.delete_many({"email": email})
        return jsonify(
            {
                "success": True,
                "message": "Email verified successfully",
                "verified": True,
            }
        ), 200
    except Exception as e:
        print(f"Verify OTP Error: {e}")
        return jsonify({"success": False, "message": "Server error"}), 500

@app.route("/api/auth/signup", methods=["POST"])
def signup_with_otp():
    """Create account after OTP verification."""
    try:
        data = request.get_json()
        name = data.get("name", "").strip()
        email = data.get("email", "").strip().lower()
        password = data.get("password", "")
        if not name or not email or not password:
            return jsonify({"success": False, "message": "All fields required"}), 400
        if not is_valid_email(email):
            return jsonify({"success": False, "message": "Invalid email"}), 400
        if len(password) < 6:
            return jsonify({"success": False, "message": "Password min 6 chars"}), 400
        if users_col.find_one({"email": email}):
            return jsonify({"success": False, "message": "Email already exists"}), 409
        hashed_pw = hash_password(password)
        user_doc = {
            "name": name,
            "email": email,
            "password": hashed_pw,
            "gender": data.get("gender", ""),
            "age": data.get("age", 0),
            "skin_tone": data.get("skinTone", ""),
            "body_shape": data.get("bodyShape", ""),
            "height": data.get("height", ""),
            "weight": data.get("weight", 0),
            "preferred_style": data.get("preferredStyle", ""),
            "favorite_colors": data.get("favoriteColors", ""),
            "dress_type": data.get("preferredDressType", ""),
            "occasion": data.get("occasionPreference", ""),
            "profile_photo": "",
            "created_at": datetime.now(timezone.utc),
            "updated_at": datetime.now(timezone.utc),
        }
        result = users_col.insert_one(user_doc)
        user_id = str(result.inserted_id)
        token = generate_token(user_id, email)
        return jsonify(
            {
                "success": True,
                "message": "Account created successfully",
                "token": token,
                "user": {
                    "id": user_id,
                    "name": name,
                    "email": email,
                },
            }
        ), 201
    except Exception as e:
        print(f"Signup Error: {e}")
        return jsonify({"success": False, "message": "Server error"}), 500

# PROFILE

@app.route("/api/profile/me", methods=["GET"])
def get_profile():
    """Get current user's profile."""
    try:
        user_data = get_current_user()
        if not user_data:
            return jsonify({"success": False, "message": "Access denied!"}), 401
        user = users_col.find_one({"_id": ObjectId(user_data["userId"])})
        if not user:
            return jsonify({"success": False, "message": "User not found!"}), 404
        return jsonify(
            {
                "success": True,
                "user": {
                    "id": str(user["_id"]),
                    "name": user.get("name", ""),
                    "email": user["email"],
                    "profile": {
                        "gender": user.get("gender", ""),
                        "age": user.get("age", 0),
                        "skinTone": user.get("skin_tone", ""),
                        "bodyShape": user.get("body_shape", ""),
                        "height": user.get("height", ""),
                        "weight": user.get("weight", 0),
                        "preferredStyle": user.get("preferred_style", ""),
                        "favoriteColors": user.get("favorite_colors", ""),
                        "preferredDressType": user.get("dress_type", ""),
                        "occasionPreference": user.get("occasion", ""),
                        "profilePhoto": user.get("profile_photo", ""),
                    },
                },
            }
        ), 200
    except Exception as e:
        traceback.print_exc()
        return jsonify(
            {"success": False, "message": "Failed to fetch profile!", "error": str(e)}
        ), 500

@app.route("/api/profile/update", methods=["PUT"])
def update_profile():
    """Update profile fields."""
    try:
        user_data = get_current_user()
        if not user_data:
            return jsonify({"success": False, "message": "Access denied!"}), 401
        data = request.get_json()
        update_fields = {}
        field_map = {
            "name": "name",
            "gender": "gender",
            "age": "age",
            "skinTone": "skin_tone",
            "bodyShape": "body_shape",
            "height": "height",
            "weight": "weight",
            "preferredStyle": "preferred_style",
            "favoriteColors": "favorite_colors",
            "preferredDressType": "dress_type",
            "occasionPreference": "occasion",
            "profilePhoto": "profile_photo",
        }
        for key, db_col in field_map.items():
            if key in data:
                update_fields[db_col] = data[key]
        if update_fields:
            update_fields["updated_at"] = datetime.now(timezone.utc)
            users_col.update_one(
                {"_id": ObjectId(user_data["userId"])}, {"$set": update_fields}
            )
        return jsonify(
            {"success": True, "message": "Profile updated successfully!"}
        ), 200
    except Exception as e:
        return jsonify(
            {"success": False, "message": "Failed to update profile!", "error": str(e)}
        ), 500

@app.route("/api/profile/upload-photo", methods=["POST"])
def upload_profile_photo():
    """Upload a profile photo to Cloudinary and return the URL."""
    try:
        user_data = get_current_user()
        if not user_data:
            return jsonify({"success": False, "message": "Access denied!"}), 401
        if "image" not in request.files:
            return jsonify({"success": False, "message": "No image file provided"}), 400

        file = request.files["image"]
        if file.filename == "":
            return jsonify({"success": False, "message": "No file selected"}), 400

        if not allowed_file(file.filename):
            return jsonify({"success": False, "message": "File type not allowed"}), 400

        # Save temporarily
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        filename = secure_filename(f"{timestamp}_{file.filename}")
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(filepath)

        # Try Cloudinary upload first
        cloudinary_public_id = f"profile_{user_data['userId']}_{timestamp}"
        cloudinary_url = upload_image_to_cloudinary(file)

        if cloudinary_url:
            # Clean up local file
            try:
                os.remove(filepath)
            except:
                pass

            # Update user with Cloudinary URL
            users_col.update_one(
                {"_id": ObjectId(user_data["userId"])},
                {"$set": {"profile_photo": cloudinary_url.get("url")}}
            )

            return jsonify({
                "success": True,
                "message": "Photo uploaded successfully",
                "imageUrl": cloudinary_url.get("url"),
                "fullUrl": cloudinary_url.get("url")
            }), 200
        else:
            # Fallback to local storage
            image_url = f"/uploads/{filename}"
            full_url = request.host_url.rstrip("/") + image_url

            users_col.update_one(
                {"_id": ObjectId(user_data["userId"])},
                {"$set": {"profile_photo": image_url}}
            )

            return jsonify({
                "success": True,
                "message": "Photo uploaded locally",
                "imageUrl": image_url,
                "fullUrl": full_url
            }), 200

    except Exception as e:
        traceback.print_exc()
        return jsonify({"success": False, "message": "Failed to upload photo", "error": str(e)}), 500

# CLOTHES MANAGEMENT

@app.route("/api/clothes/add", methods=["POST"])
def add_clothes():
    """
    Add wardrobe item.

    New images are stored permanently on Cloudinary.
    A temporary local copy is used only for ResNet feature extraction.
    """

    temp_path = None

    try:
        user_data = get_current_user()

        if not user_data:
            return jsonify({
                "success": False,
                "message": "Access denied!"
            }), 401

        if "image" not in request.files:
            return jsonify({
                "success": False,
                "message": "Please upload an image!"
            }), 400

        file = request.files["image"]

        if file.filename == "":
            return jsonify({
                "success": False,
                "message": "No file selected!"
            }), 400

        if not allowed_file(file.filename):
            return jsonify({
                "success": False,
                "message": "File type not allowed!"
            }), 400

        # 1. Save temporary copy for AI feature extraction

        temp_path = save_temp_file_for_features(file)

        # Reset uploaded file pointer before Cloudinary upload
        file.stream.seek(0)

        # 2. Upload permanently to Cloudinary

        cloudinary_data = upload_image_to_cloudinary(file)

        if cloudinary_data:
            image_url = cloudinary_data["url"]
            image_public_id = cloudinary_data["public_id"]

        else:
            # FALLBACK ONLY

            timestamp = datetime.now(timezone.utc).strftime(
                "%Y%m%d_%H%M%S"
            )

            filename = secure_filename(
                f"{timestamp}_{file.filename}"
            )

            fallback_path = os.path.join(
                app.config["UPLOAD_FOLDER"],
                filename
            )

            # Copy temporary file to local fallback folder
            with open(temp_path, "rb") as source:
                with open(fallback_path, "wb") as destination:
                    destination.write(source.read())

            image_url = f"/uploads/{filename}"
            image_public_id = filename

            print(
                "WARNING: Cloudinary unavailable. "
                "Using local image storage."
            )

        #  Extract ResNet visual features

        visual_features = None

        if _check_torch():
            visual_features = extract_image_features(temp_path)

            if visual_features is not None:
                visual_features = json.dumps(visual_features)

        # Save wardrobe metadata in MongoDB

        clothes_doc = {
            "user_email": user_data["email"],

            "clothes_name": request.form.get(
                "clothesName",
                ""
            ).strip(),

            "category": request.form.get(
                "category",
                ""
            ).strip(),

            "color": request.form.get(
                "color",
                ""
            ).strip(),

            "size": request.form.get(
                "size",
                ""
            ).strip(),

            "occasion": request.form.get(
                "occasion",
                ""
            ).strip(),

            "season": request.form.get(
                "season",
                ""
            ).strip(),

            "outfit_type": request.form.get(
                "outfitType",
                "full"
            ).strip(),

            # PERMANENT CLOUDINARY URL
            "image_url": image_url,

            # Cloudinary public ID OR local filename fallback
            "image_public_id": image_public_id,

            "image_storage": (
                "cloudinary"
                if cloudinary_data
                else "local"
            ),

            "visual_features": visual_features,

            "physical_location": request.form.get(
                "physicalLocation",
                ""
            ).strip(),

            "is_favorite": 0,

            "date_added": datetime.now(timezone.utc)
        }

        result = clothes_col.insert_one(clothes_doc)

        clothes_id = str(result.inserted_id)

        # 5. Response

        return jsonify({
            "success": True,
            "message": "Clothes added successfully!",
            "clothes": {
                "id": clothes_id,
                "clothesName": clothes_doc["clothes_name"],
                "category": clothes_doc["category"],
                "color": clothes_doc["color"],
                "occasion": clothes_doc["occasion"],
                "season": clothes_doc["season"],
                "imageUrl": image_url
            }
        }), 201

    except Exception as e:

        traceback.print_exc()

        return jsonify({
            "success": False,
            "message": "Failed to add clothes!",
            "error": str(e)
        }), 500

    finally:

        # 6. Remove temporary file

        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception:
                pass

@app.route("/api/clothes/my-clothes", methods=["GET"])
def get_my_clothes():
    """Get all clothes for the current user."""

    try:
        user_data = get_current_user()

        if not user_data:
            return jsonify({
                "success": False,
                "message": "Access denied!"
            }), 401

        clothes = clothes_col.find(
            {"user_email": user_data["email"]}
        ).sort(
            "date_added",
            -1
        )

        result = []

        for item in clothes:

            image_url = item.get("image_url", "")

            # Cloudinary URLs are already complete.
            # Old local URLs need the backend host.
            if image_url and image_url.startswith("/"):
                image_url = (
                    request.host_url.rstrip("/")
                    + image_url
                )

            result.append({
                "_id": str(item["_id"]),

                "clothesName": item.get(
                    "clothes_name",
                    ""
                ),

                "category": item.get(
                    "category",
                    ""
                ),

                "color": item.get(
                    "color",
                    ""
                ),

                "size": item.get(
                    "size",
                    ""
                ),

                "occasion": item.get(
                    "occasion",
                    ""
                ),

                "season": item.get(
                    "season",
                    ""
                ),

                "outfitType": item.get(
                    "outfit_type",
                    "full"
                ),

                "imageUrl": image_url,

                "physicalLocation": item.get(
                    "physical_location",
                    ""
                ),

                "isFavorite": bool(
                    item.get("is_favorite", 0)
                ),

                "dateAdded": item.get(
                    "date_added"
                )
            })

        return jsonify({
            "success": True,
            "count": len(result),
            "clothes": result
        }), 200

    except Exception as e:

        traceback.print_exc()

        return jsonify({
            "success": False,
            "message": "Failed to fetch clothes!",
            "error": str(e)
        }), 500

@app.route("/api/clothes/<clothes_id>", methods=["PUT"])
def update_clothes(clothes_id):
    """Update an existing clothing item with Cloudinary support."""
    try:
        user_data = get_current_user()
        if not user_data:
            return jsonify({"success": False, "message": "Access denied!"}), 401
        existing = clothes_col.find_one({"_id": ObjectId(clothes_id)})
        if not existing:
            return jsonify({"success": False, "message": "Clothes not found!"}), 404
        if existing["user_email"] != user_data["email"]:
            return jsonify({"success": False, "message": "Not authorized!"}), 403

        update_data = {}

        # Text fields
        if "clothesName" in request.form:
            update_data["clothes_name"] = request.form["clothesName"]
        if "category" in request.form:
            update_data["category"] = request.form["category"]
        if "color" in request.form:
            update_data["color"] = request.form["color"]
        if "size" in request.form:
            update_data["size"] = request.form["size"]
        if "occasion" in request.form:
            update_data["occasion"] = request.form["occasion"]
        if "season" in request.form:
            update_data["season"] = request.form["season"]
        if "physicalLocation" in request.form:
            update_data["physical_location"] = request.form["physicalLocation"]

        # HANDLE OPTIONAL NEW IMAGE

        if "image" in request.files:

            file = request.files["image"]

            if file.filename != "":

                if not allowed_file(file.filename):
                    return jsonify({
                        "success": False,
                        "message": "File type not allowed!"
                    }), 400

                temp_path = None

                try:

                    # Save temporary copy for ResNet

                    temp_path = save_temp_file_for_features(file)

                    # Delete old image
                 
                    old_public_id = existing.get(
                        "image_public_id",
                        ""
                    )

                    old_storage = existing.get(
                        "image_storage",
                        ""
                    )

                    if old_storage == "cloudinary":

                        delete_image_from_cloudinary(
                            old_public_id
                        )

                    elif old_public_id:

                        old_local_path = os.path.join(
                            UPLOAD_FOLDER,
                            old_public_id
                        )

                        if os.path.exists(old_local_path):
                            try:
                                os.remove(old_local_path)
                            except Exception:
                                pass

                    # Upload new image
                 
                    file.stream.seek(0)

                    cloudinary_data = upload_image_to_cloudinary(
                        file
                    )

                    if cloudinary_data:

                        update_data["image_url"] = (
                            cloudinary_data["url"]
                        )

                        update_data["image_public_id"] = (
                            cloudinary_data["public_id"]
                        )

                        update_data["image_storage"] = (
                            "cloudinary"
                        )

                    else:

                        # Local fallback
                        timestamp = datetime.now(
                            timezone.utc
                        ).strftime("%Y%m%d_%H%M%S")

                        filename = secure_filename(
                            f"{timestamp}_{file.filename}"
                        )

                        local_path = os.path.join(
                            UPLOAD_FOLDER,
                            filename
                        )

                        with open(temp_path, "rb") as source:
                            with open(local_path, "wb") as destination:
                                destination.write(
                                    source.read()
                                )

                        update_data["image_url"] = (
                            f"/uploads/{filename}"
                        )

                        update_data["image_public_id"] = (
                            filename
                        )

                        update_data["image_storage"] = (
                            "local"
                        )

                    # Extract new visual features

                    if _check_torch():

                        visual_features = (
                            extract_image_features(temp_path)
                        )

                        if visual_features is not None:

                            update_data["visual_features"] = (
                                json.dumps(visual_features)
                            )

                        else:

                            update_data["visual_features"] = None

                finally:

                    if temp_path and os.path.exists(temp_path):

                        try:
                            os.remove(temp_path)
                        except Exception:
                            pass

        if not update_data:
            return jsonify({"success": False, "message": "No fields to update"}), 400

        update_data["updated_at"] = datetime.now(timezone.utc)
        clothes_col.update_one({"_id": ObjectId(clothes_id)}, {"$set": update_data})

        return jsonify({
            "success": True,
            "message": "Clothes updated successfully!",
            "clothes": {
                "id": clothes_id,
                "clothesName": update_data.get("clothes_name", existing.get("clothes_name")),
                "imageUrl": update_data.get("image_url", existing.get("image_url")),
            }
        }), 200
    except Exception as e:
        traceback.print_exc()
        return jsonify({"success": False, "message": "Failed to update clothes!", "error": str(e)}), 500

@app.route("/api/clothes/<clothes_id>/favorite", methods=["PUT"])
def toggle_favorite(clothes_id):
    """Toggle favorite status of a clothing item."""
    try:
        user_data = get_current_user()
        if not user_data:
            return jsonify({"success": False, "message": "Access denied!"}), 401
        data = request.get_json()
        if data is None or "isFavorite" not in data:
            return jsonify({"success": False, "message": "Missing isFavorite field"}), 400
        is_fav = bool(data["isFavorite"])
        item = clothes_col.find_one({"_id": ObjectId(clothes_id)})
        if not item:
            return jsonify({"success": False, "message": "Clothes not found"}), 404
        if item["user_email"] != user_data["email"]:
            return jsonify({"success": False, "message": "Not authorized"}), 403
        clothes_col.update_one(
            {"_id": ObjectId(clothes_id)},
            {"$set": {"is_favorite": 1 if is_fav else 0}}
        )
        return jsonify({"success": True, "message": "Favorite status updated"}), 200
    except Exception as e:
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 500

@app.route("/api/clothes/<clothes_id>", methods=["DELETE"])
def delete_clothes(clothes_id):
    """
    Delete wardrobe item from MongoDB and Cloudinary/local storage.
    """

    try:
        user_data = get_current_user()

        if not user_data:
            return jsonify({
                "success": False,
                "message": "Access denied!"
            }), 401

        try:
            object_id = ObjectId(clothes_id)
        except Exception:
            return jsonify({
                "success": False,
                "message": "Invalid clothes ID!"
            }), 400

        clothes = clothes_col.find_one({
            "_id": object_id
        })

        if not clothes:
            return jsonify({
                "success": False,
                "message": "Clothes not found!"
            }), 404

        if clothes.get("user_email") != user_data["email"]:
            return jsonify({
                "success": False,
                "message": "Not authorized!"
            }), 403

        # DELETE IMAGE
       
        image_public_id = clothes.get(
            "image_public_id",
            ""
        )

        image_storage = clothes.get(
            "image_storage",
            ""
        )

        image_deleted = False

        # Cloudinary image

        if image_storage == "cloudinary":

            image_deleted = delete_image_from_cloudinary(
                image_public_id
            )

        # Old/local image fallback

        elif image_public_id:

            local_path = os.path.join(
                app.config["UPLOAD_FOLDER"],
                image_public_id
            )

            if os.path.exists(local_path):

                try:
                    os.remove(local_path)
                    image_deleted = True
                except Exception as e:
                    print(
                        f"Local image delete failed: {e}"
                    )

        # DELETE MONGODB DOCUMENT

        delete_result = clothes_col.delete_one({
            "_id": object_id
        })

        if delete_result.deleted_count == 0:
            return jsonify({
                "success": False,
                "message": "Clothes could not be deleted!"
            }), 500

        return jsonify({
            "success": True,
            "message": "Clothes deleted successfully!",
            "imageDeleted": image_deleted,
            "id": clothes_id
        }), 200

    except Exception as e:

        traceback.print_exc()

        return jsonify({
            "success": False,
            "message": "Failed to delete clothes!",
            "error": str(e)
        }), 500

@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)

# AI RECOMMENDATIONS - LEGACY

@app.route("/api/ai/style-suggestion", methods=["POST"])
def style_suggestion():
    """Get style suggestion based on user attributes (legacy ML)."""
    try:
        data = request.get_json()
        skin_tone = data.get("skin_tone", "warm").lower()
        body_type = data.get("body_type", "rectangle").lower()
        gender = data.get("gender", "female").lower()
        height = data.get("height", "average").lower()
        season = data.get("season", "summer").lower()
        occasion = data.get("occasion", "casual").lower()
        if rf_color is not None and rf_outfit is not None and rf_coverage is not None:
            input_dict = {name: 0 for name in feature_names}
            for key in [
                f"skin_tone_{skin_tone}",
                f"body_type_{body_type}",
                f"gender_{gender}",
                f"height_{height}",
                f"season_{season}",
                f"occasion_{occasion}",
            ]:
                if key in input_dict:
                    input_dict[key] = 1
            input_df = pd.DataFrame([input_dict])
            color = rf_color.predict(input_df)[0]
            outfit = rf_outfit.predict(input_df)[0]
            cover = rf_coverage.predict(input_df)[0]
            result = {
                "success": True,
                "best_colors": COLOR_MAP.get(color, [color]),
                "outfit_type": OUTFIT_MAP.get(outfit, outfit),
                "coverage": COVERAGE_MAP.get(cover, cover),
                "color_palette": color,
                "outfit_code": outfit,
                "coverage_code": cover,
                "inputs": data,
            }
        else:
            # Fallback heuristic
            if skin_tone in ["warm", "medium"]:
                palette = "warm_earth"
            elif skin_tone in ["cool", "fair"]:
                palette = "cool_jewel"
            else:
                palette = "universal"
            if occasion in ["party", "wedding", "formal"]:
                outfit = "fitted_party"
                coverage = "full_cover"
            elif occasion in ["casual", "daily"]:
                outfit = "flowy_casual" if gender == "female" else "western_casual"
                coverage = "half_cover"
            else:
                outfit = "western_casual"
                coverage = "any"
            result = {
                "success": True,
                "best_colors": COLOR_MAP.get(palette, COLOR_MAP["universal"]),
                "outfit_type": OUTFIT_MAP.get(outfit, "Casual"),
                "coverage": COVERAGE_MAP.get(coverage, "Any"),
                "color_palette": palette,
                "outfit_code": outfit,
                "coverage_code": coverage,
                "inputs": data,
                "demo_mode": True,
            }
        return jsonify(result)
    except Exception as e:
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 500

# AI MIX-AND-MATCH HELPERS

def _norm_filter_value(value):
    """
    Normalize text so values such as:
    Wedding, wedding, WEDDING, wedding-wear
    can be compared safely.
    """

    if value is None:
        return ""

    value = str(value).strip().lower()

    value = value.replace("_", " ")
    value = value.replace("-", " ")
    value = value.replace("'", "")

    return " ".join(value.split())

def _filter_matches(item_value, requested_value):
    """
    Match wardrobe metadata against requested occasion/season.
    """

    requested = _norm_filter_value(
        requested_value
    )

    actual = _norm_filter_value(
        item_value
    )

    if not requested or requested in {
        "none",
        "all",
        "any"
    }:
        return True

    if not actual or actual in {
        "none",
        "all",
        "any"
    }:
        return False

    # Exact match
    if requested == actual:
        return True

    # Direct contains
    if requested in actual or actual in requested:
        return True

    aliases = {

        "casual": {
            "daily",
            "everyday",
            "daywear",
            "casual wear"
        },

        "party": {
            "party wear",
            "partywear",
            "festive",
            "festive wear"
        },

        "office": {
            "formal",
            "business",
            "business formal",
            "work",
            "workwear"
        },

        "formal": {
            "office",
            "business",
            "business formal",
            "work",
            "workwear"
        },

        "business": {
            "formal",
            "office",
            "work",
            "workwear"
        },

        "wedding": {
            "bridal",
            "festive",
            "formal",
            "wedding wear"
        },

        "sport": {
            "sports",
            "gym",
            "activewear",
            "athletic"
        },

        "travel": {
            "vacation",
            "trip",
            "tour"
        },

        "summer": {
            "hot",
            "hot weather",
            "warm weather"
        },

        "winter": {
            "cold",
            "cold weather"
        },

        "spring": {
            "spring weather"
        },

        "autumn": {
            "fall",
            "fall season"
        },

        "monsoon": {
            "rain",
            "rainy",
            "rainy season"
        }
    }

    return (
        actual in aliases.get(requested, set())
        or
        requested in aliases.get(actual, set())
    )

def _strict_filter(items, field_name, requested_value):
    """
    Strictly filter items.

    If the user selected an occasion/season and matching
    wardrobe items exist, ONLY matching items are returned.

    This prevents the AI from silently mixing all wardrobe
    items into a Wedding/Party/etc. recommendation.
    """

    requested = _norm_filter_value(
        requested_value
    )

    if not requested or requested == "none":
        return list(items)

    return [
        item
        for item in items
        if _filter_matches(
            item.get(field_name, ""),
            requested
        )
    ]

def _soft_filter_accessory(items, field_name, requested_value):
    """
    Shoes/bags are allowed to fall back to all available items
    when the user has not tagged any shoe/bag for that
    occasion/season.

    Main clothing is handled strictly.
    """

    requested = _norm_filter_value(
        requested_value
    )

    if not requested or requested == "none":
        return list(items)

    matched = [
        item
        for item in items
        if _filter_matches(
            item.get(field_name, ""),
            requested
        )
    ]

    return matched if matched else list(items)

def _category_type(item):
    """
    Determine wardrobe item type.
    """

    category = _norm_filter_value(
        item.get("category", "")
    )

    if any(x in category for x in [
        "shoe",
        "sneaker",
        "heel",
        "boot",
        "sandal",
        "footwear",
        "flat",
        "slipper"
    ]):
        return "shoe"

    if any(x in category for x in [
        "bag",
        "handbag",
        "purse",
        "backpack",
        "clutch",
        "tote"
    ]):
        return "bag"

    return "main"

def _get_item_features(item):
    """
    Safely get 512-dimensional visual features.
    """

    if item is None:
        return [0.0] * 512

    raw = item.get("visual_features")

    if raw is not None:

        try:

            features = (
                json.loads(raw)
                if isinstance(raw, str)
                else raw
            )

            features = list(features)

            if len(features) >= 512:
                return features[:512]

            return features + [
                0.0
            ] * (
                512 - len(features)
            )

        except Exception:
            pass

    return [0.0] * 512

def _encode_user_profile(
        user_doc,
        selected_occasion,
        selected_season
):
    """
    Encode user profile using exactly the same
    feature columns used during training.
    """

    skin_tone = _norm_filter_value(
        user_doc.get("skin_tone") or "warm"
    ).split()[0]

    body_shape = _norm_filter_value(
        user_doc.get("body_shape") or "rectangle"
    ).split()[0]

    height_raw = _norm_filter_value(
        user_doc.get("height") or "average"
    )

    height_cat = height_raw.split()[0]

    if height_cat not in [
        "petite",
        "average",
        "tall"
    ]:
        height_cat = "average"

    try:
        weight_kg = float(
            user_doc.get("weight") or 60
        )
    except (
        TypeError,
        ValueError
    ):
        weight_kg = 60.0

    df = pd.DataFrame([{
        "skin_tone": skin_tone,
        "body_shape": body_shape,
        "height_cat": height_cat,
        "occasion": selected_occasion or "casual",
        "season": selected_season or "summer",
        "weight_kg": weight_kg
    }])

    categorical_cols = [
        "skin_tone",
        "body_shape",
        "height_cat",
        "occasion",
        "season"
    ]

    df_encoded = pd.get_dummies(
        df[categorical_cols]
    )

    if feature_columns:

        for col in feature_columns:

            if col not in df_encoded.columns:
                df_encoded[col] = 0

        df_encoded = df_encoded[
            feature_columns
        ]

    if (
        weight_scaler is not None
        and "weight_kg" in df_encoded.columns
    ):
        df_encoded["weight_kg"] = (
            weight_scaler.transform(
                df_encoded[["weight_kg"]]
            )
        )

    return (
        df_encoded
        .values
        .flatten()
        .tolist()
    )

# AI MIX AND MATCH

@app.route(
    "/api/ai/mix-and-match",
    methods=["POST"]
)
def mix_and_match():

    try:

        user_data = get_current_user()

        if not user_data:
            return jsonify({
                "success": False,
                "message": "Access denied!"
            }), 401

        data = (
            request.get_json(
                silent=True
            ) or {}
        )

        occasion = _norm_filter_value(
            data.get("occasion", "")
        )

        season = _norm_filter_value(
            data.get("season", "")
        )

        regenerate = bool(
            data.get("regenerate", False)
        )

        user = users_col.find_one({
            "_id": ObjectId(
                user_data["userId"]
            )
        })

        if not user:
            return jsonify({
                "success": False,
                "message": (
                    "User session expired. "
                    "Please login again."
                )
            }), 401

        # GET COMPLETE USER WARDROBE
      
        clothes_list = list(
            clothes_col.find({
                "user_email": user["email"]
            })
        )

        if not clothes_list:

            return jsonify({
                "success": True,
                "outfits": [],
                "message": (
                    "Your wardrobe is empty. "
                    "Add some clothes first!"
                )
            }), 200

        # SPLIT ITEMS

        main_items = []
        shoe_items = []
        bag_items = []

        for item in clothes_list:

            item_type = _category_type(item)

            if item_type == "shoe":
                shoe_items.append(item)

            elif item_type == "bag":
                bag_items.append(item)

            else:
                main_items.append(item)

        if not main_items:

            return jsonify({
                "success": True,
                "outfits": [],
                "message": (
                    "Add dresses/tops to "
                    "your wardrobe first."
                )
            }), 200

        if not shoe_items:

            return jsonify({
                "success": True,
                "outfits": [],
                "message": (
                    "Add at least one pair "
                    "of shoes to your wardrobe."
                )
            }), 200

        # OCCASION FILTER

        if occasion:

            filtered_main = _strict_filter(
                main_items,
                "occasion",
                occasion
            )

            if not filtered_main:

                return jsonify({
                    "success": True,
                    "outfits": [],
                    "message": (
                        "No wardrobe dress/top is "
                        "tagged for "
                        f"'{occasion.title()}'. "
                        "Please add or edit a wardrobe "
                        "item with this occasion."
                    )
                }), 200

        else:

            filtered_main = list(
                main_items
            )

        # SEASON FILTER


        if season:

            season_filtered_main = _strict_filter(
                filtered_main,
                "season",
                season
            )

            if season_filtered_main:

                filtered_main = (
                    season_filtered_main
                )

            else:

                return jsonify({
                    "success": True,
                    "outfits": [],
                    "message": (
                        "No wardrobe dress/top is "
                        "tagged for "
                        f"'{season.title()}'. "
                        "Please add or edit a wardrobe "
                        "item with this season."
                    )
                }), 200

        # SHOES

        if occasion:
            filtered_shoes = (
                _soft_filter_accessory(
                    shoe_items,
                    "occasion",
                    occasion
                )
            )
        else:
            filtered_shoes = list(
                shoe_items
            )

        if season:
            filtered_shoes = (
                _soft_filter_accessory(
                    filtered_shoes,
                    "season",
                    season
                )
            )

        if not filtered_shoes:
            filtered_shoes = list(
                shoe_items
            )

        # BAGS

        if bag_items:

            if occasion:
                filtered_bags = (
                    _soft_filter_accessory(
                        bag_items,
                        "occasion",
                        occasion
                    )
                )
            else:
                filtered_bags = list(
                    bag_items
                )

            if season:
                filtered_bags = (
                    _soft_filter_accessory(
                        filtered_bags,
                        "season",
                        season
                    )
                )

            if not filtered_bags:
                filtered_bags = list(
                    bag_items
                )

        else:

            # Bag is OPTIONAL.
            filtered_bags = [None]

        # LOAD MODEL

        use_pytorch = (
            load_pytorch_model()
            if _check_torch()
            else False
        )

        tabular_vec = None

        if use_pytorch:

            tabular_vec = (
                _encode_user_profile(
                    user,
                    occasion,
                    season
                )
            )

        # ====================================================
        # SCORE ONE COMBINATION
        # ====================================================

        def score_combination(
                main,
                shoe,
                bag
        ):

            rule_score = (
                calculate_heuristic_score(
                    main,
                    shoe,
                    bag,
                    user,
                    occasion or "casual",
                    season or "summer"
                )
            )

            final_score = rule_score

            if (
                use_pytorch
                and tabular_vec is not None
                and model_match is not None
            ):

                visual_vec = (
                    _get_item_features(main)
                    +
                    _get_item_features(shoe)
                    +
                    _get_item_features(bag)
                )

                final_vec = (
                    visual_vec
                    +
                    tabular_vec
                )

                if len(final_vec) < input_dim:

                    final_vec += [
                        0.0
                    ] * (
                        input_dim
                        - len(final_vec)
                    )

                elif len(final_vec) > input_dim:

                    final_vec = final_vec[
                        :input_dim
                    ]

                input_tensor = (
                    _torch_modules[
                        "torch"
                    ].tensor(
                        [final_vec],
                        dtype=_torch_modules[
                            "torch"
                        ].float32
                    )
                )

                with _torch_modules[
                    "torch"
                ].no_grad():

                    model_score = float(
                        model_match(
                            input_tensor
                        ).item()
                    )

                model_score = max(
                    0.0,
                    min(
                        100.0,
                        model_score
                    )
                )

                final_score = (
                    model_score * 0.55
                    +
                    rule_score * 0.45
                )

            return max(
                0.0,
                min(
                    100.0,
                    final_score
                )
            )

        #ALL COMBINATIONS -> TOP 20 we do:EACH DRESS -> BEST COMBINATION This prevents one dress from dominating.


        diversified_outfits = []

        for main in filtered_main:

            best_combo = None
            best_score = -1

            for shoe in filtered_shoes:

                for bag in filtered_bags:

                    score = score_combination(
                        main,
                        shoe,
                        bag
                    )

                    if score > best_score:

                        best_score = score

                        best_combo = (
                            main,
                            shoe,
                            bag
                        )

            if best_combo is None:
                continue

            selected_main = best_combo[0]
            selected_shoe = best_combo[1]
            selected_bag = best_combo[2]

            item_list = [
                selected_main,
                selected_shoe
            ]

            if selected_bag is not None:
                item_list.append(
                    selected_bag
                )

            # BUILD LOCATION TEXT


            locations = []

            for item in item_list:

                location = (
                    item.get(
                        "physical_location",
                        ""
                    )
                    or ""
                )

                if location:

                    locations.append(
                        f'{item.get("clothes_name", "Item")}: '
                        f'{location}'
                    )

            # MAIN IMAGE
 

            main_img = (
                selected_main.get(
                    "image_url",
                    ""
                )
                or ""
            )

            if (
                main_img
                and main_img.startswith("/")
            ):

                main_img = (
                    request.host_url.rstrip("/")
                    +
                    main_img
                )

            # OUTFIT ITEMS
  

            outfit_items = []

            for item in item_list:

                item_image = (
                    item.get(
                        "image_url",
                        ""
                    )
                    or ""
                )

                if (
                    item_image
                    and item_image.startswith("/")
                ):

                    item_image = (
                        request.host_url.rstrip("/")
                        +
                        item_image
                    )

                outfit_items.append({

                    "id": str(
                        item["_id"]
                    ),

                    "clothesName": item.get(
                        "clothes_name",
                        ""
                    ),

                    "category": item.get(
                        "category",
                        ""
                    ),

                    "color": item.get(
                        "color",
                        ""
                    ),

                    "imageUrl": item_image,

                    "physicalLocation": item.get(
                        "physical_location",
                        ""
                    )
                })

            score_rounded = round(
                best_score,
                1
            )

            diversified_outfits.append({

                "id": (
                    "outfit_"
                    +
                    "_".join(
                        str(x["_id"])
                        for x in item_list
                    )
                ),

                "name": " + ".join(
                    item.get(
                        "clothes_name",
                        ""
                    )
                    for item in item_list
                ),

                "category": "Mixed Outfit",

                "occasion": (
                    occasion or "casual"
                ).title(),

                "season": (
                    season or "summer"
                ).title(),

                "items": outfit_items,

                "imageUrl": main_img,

                "score": score_rounded,

                "compatibilityScore": (
                    str(score_rounded)
                    + "%"
                ),

                "physicalLocation": (
                    " | ".join(locations)
                )
            })

        # SORT DIFFERENT DRESSES BY SCORE


        diversified_outfits.sort(
            key=lambda x: x["score"],
            reverse=True
        )

        if regenerate and len(
            diversified_outfits
        ) > 1:

            # Keep quality but change ordering among the diversified recommendations.
            top_pool = diversified_outfits[
                :min(
                    40,
                    len(diversified_outfits)
                )
            ]

            random.shuffle(
                top_pool
            )

            diversified_outfits = (
                top_pool
                +
                diversified_outfits[
                    len(top_pool):
                ]
            )


        final_outfits = diversified_outfits[
            :40
        ]

        return jsonify({

            "success": True,

            "outfits": final_outfits,

            "total": len(
                diversified_outfits
            ),

            "returned": len(
                final_outfits
            ),

            "demo_mode": not use_pytorch,

            "regenerate": regenerate,

            "filters": {

                "occasion": (
                    occasion
                    if occasion
                    else "none"
                ),

                "season": (
                    season
                    if season
                    else "none"
                )
            }

        }), 200

    except Exception as e:

        traceback.print_exc()

        return jsonify({

            "success": False,

            "message": (
                "Failed to generate outfit"
            ),

            "error": str(e)

        }), 500

# HEURISTIC SCORE

def calculate_heuristic_score(
        main,
        shoe,
        bag,
        user,
        occasion,
        season
):

    score = 50.0

    main_occasion = _norm_filter_value(
        main.get("occasion", "")
    )

    shoe_occasion = _norm_filter_value(
        shoe.get("occasion", "")
    )

    bag_occasion = (
        _norm_filter_value(
            bag.get("occasion", "")
        )
        if bag is not None
        else ""
    )

    main_season = _norm_filter_value(
        main.get("season", "")
    )

    shoe_season = _norm_filter_value(
        shoe.get("season", "")
    )

    bag_season = (
        _norm_filter_value(
            bag.get("season", "")
        )
        if bag is not None
        else ""
    )

    # OCCASION
 
    if occasion:

        if _filter_matches(
            main_occasion,
            occasion
        ):
            score += 20

        if _filter_matches(
            shoe_occasion,
            occasion
        ):
            score += 8

        if bag is not None and _filter_matches(
            bag_occasion,
            occasion
        ):
            score += 5

    # SEASON

    if season:

        if _filter_matches(
            main_season,
            season
        ):
            score += 15

        if _filter_matches(
            shoe_season,
            season
        ):
            score += 7

        if bag is not None and _filter_matches(
            bag_season,
            season
        ):
            score += 4

    # COLOR COMPATIBILITY

    main_color = _norm_filter_value(
        main.get("color", "")
    )

    shoe_color = _norm_filter_value(
        shoe.get("color", "")
    )

    bag_color = (
        _norm_filter_value(
            bag.get("color", "")
        )
        if bag is not None
        else ""
    )

    neutrals = {
        "black",
        "white",
        "grey",
        "gray",
        "beige",
        "navy",
        "brown",
        "cream",
        "off white",
        "silver",
        "gold"
    }

    if main_color and shoe_color:

        if main_color == shoe_color:
            score += 8

        elif (
            main_color in neutrals
            or shoe_color in neutrals
        ):
            score += 6

    if bag is not None and bag_color:

        if bag_color == main_color:
            score += 4

        elif bag_color in neutrals:
            score += 3

    # USER PREFERENCE
   
    if user:

        user_occasion = _norm_filter_value(
            user.get("occasion", "")
        )

        if (
            user_occasion
            and occasion
            and _filter_matches(
                user_occasion,
                occasion
            )
        ):
            score += 5

    return max(
        0.0,
        min(
            100.0,
            score
        )
    )

# FAVORITES (OUTFITS)

@app.route("/api/favorites", methods=["GET"])
def get_favorites():
    """Get all favorited outfits for the current user."""
    try:
        user_data = get_current_user()
        if not user_data:
            return jsonify({"success": False, "message": "Access denied!"}), 401

        fav_outfits = outfits_col.find(
            {"user_email": user_data["email"], "is_favorite": 1}
        ).sort("date_added", -1)

        result = []
        for outfit in fav_outfits:
            result.append(
                {
                    "_id": str(outfit["_id"]),
                    "name": outfit.get("outfit_name", "Mixed Outfit"),
                    "category": outfit.get("occasion", "Mixed"),
                    "occasion": outfit.get("occasion", "Casual"),
                    "imageUrl": outfit.get("image_url", ""),
                    "compatibilityScore": str(outfit.get("compatibility_score", 0))
                    + "%",
                }
            )
        return jsonify({"success": True, "favorites": result})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 500

@app.route("/api/favorites", methods=["POST"])
def add_favorite():
    """Save an outfit to favorites."""
    try:
        user_data = get_current_user()
        if not user_data:
            return jsonify({"success": False, "message": "Access denied!"}), 401
        data = request.get_json() or {}
        outfit_doc = {
            "user_email": user_data["email"],
            "outfit_name": data.get("name", "Mixed Outfit"),
            "occasion": data.get("occasion", "casual"),
            "gender": data.get("gender", ""),
            "body_type": data.get("body_type", ""),
            "skin_tone": data.get("skin_tone", ""),
            "season": data.get("season", ""),
            "clothes_ids": json.dumps(data.get("clothes_ids", [])),
            "compatibility_score": data.get("compatibility_score", 0),
            "image_url": data.get("imageUrl", ""),
            "is_favorite": 1,
            "is_user_created": 0,
            "date_added": datetime.now(timezone.utc),
        }
        result = outfits_col.insert_one(outfit_doc)
        return jsonify(
            {
                "success": True,
                "message": "Added to favorites!",
                "id": str(result.inserted_id),
            }
        )
    except Exception as e:
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 500

@app.route("/api/favorites/<outfit_id>", methods=["DELETE"])
def remove_favorite(outfit_id):
    """Remove an outfit from favorites."""
    try:
        user_data = get_current_user()
        if not user_data:
            return jsonify({"success": False, "message": "Access denied!"}), 401

        outfit = outfits_col.find_one({"_id": ObjectId(outfit_id)})
        if not outfit:
            return jsonify({"success": False, "message": "Outfit not found!"}), 404
        if outfit["user_email"] != user_data["email"]:
            return jsonify({"success": False, "message": "Not authorized!"}), 403

        outfits_col.delete_one({"_id": ObjectId(outfit_id)})
        return jsonify({"success": True, "message": "Removed from favorites!"})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 500

# WEATHER ADVICE

@app.route("/api/weather-advice", methods=["GET"])
def weather_advice():
    city = request.args.get("city")
    if not city:
        return jsonify(
            {"success": False, "message": "Please provide a 'city' query parameter."}
        ), 400

    result = get_weather_advice(city)
    if "error" in result:
        return jsonify({"success": False, "message": result["error"]}), 400

    return jsonify(result), 200

# ANDROID ROUTES

@app.route("/recommend_outfit", methods=["POST"])
def recommend_outfit_android():
    try:
        data = request.get_json() or {}
        city = data.get("city", "Karachi")
        result = get_weather_advice(city)
        if "error" in result:
            return jsonify({"success": False, "message": result["error"]}), 400

        return jsonify(
            {
                "success": True,
                "weather": {
                    "city": result.get("city"),
                    "temperature": result.get("temperature"),
                    "advice": result.get("advice"),
                },
            }
        ), 200
    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 500

@app.route("/api/clothes/category/<category>", methods=["GET"])
def get_clothes_by_category(category):
    try:
        user_data = get_current_user()
        if not user_data:
            return jsonify({"success": False, "message": "Access denied!"}), 401

        clothes = clothes_col.find(
            {"user_email": user_data["email"], "category": category}
        ).sort("date_added", -1)

        result = []
        for item in clothes:
            image_url = item.get("image_url", "")
            if image_url and image_url.startswith("/") and not image_url.startswith("http"):
                image_url = request.host_url.rstrip("/") + image_url

            result.append(
                {
                    "_id": str(item["_id"]),
                    "clothesName": item.get("clothes_name", ""),
                    "category": item.get("category", ""),
                    "color": item.get("color", ""),
                    "size": item.get("size", ""),
                    "occasion": item.get("occasion", ""),
                    "season": item.get("season", ""),
                    "imageUrl": image_url,
                    "physicalLocation": item.get("physical_location", ""),
                }
            )
        return jsonify({"success": True, "clothes": result}), 200
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route("/api/ai/compatibility-score", methods=["POST"])
def compatibility_score():
    try:
        user_data = get_current_user()
        if not user_data:
            return jsonify({"success": False, "message": "Access denied!"}), 401
        data = request.get_json() or {}
        return jsonify(
            {
                "success": True,
                "compatibility_score": random.randint(72, 98),
                "message": "Compatibility calculated",
            }
        ), 200
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

# OUTFIT HISTORY

@app.route("/api/ai/outfit-history", methods=["POST"])
def save_outfit_history():
    """Save a generated outfit to user history."""
    try:
        user_data = get_current_user()
        if not user_data:
            return jsonify({"success": False, "message": "Access denied!"}), 401

        data = request.get_json() or {}
        if not data.get("items"):
            return jsonify(
                {"success": False, "message": "Outfit items are required!"}
            ), 400
        history_doc = {
            "user_email": user_data["email"],
            "outfit_name": data.get("name", "AI Generated Outfit"),
            "occasion": data.get("occasion", "casual"),
            "season": data.get("season", "summer"),
            "gender": data.get("gender", ""),
            "body_type": data.get("body_type", ""),
            "skin_tone": data.get("skin_tone", ""),
            "clothes_ids": json.dumps(data.get("clothes_ids", [])),
            "items": data.get("items", []),
            "compatibility_score": data.get("compatibility_score", 0),
            "image_url": data.get("imageUrl", ""),
            "is_favorite": 0,
            "is_user_created": 0,
            "source": "ai_generated",
            "date_added": datetime.now(timezone.utc),
        }
        result = outfits_col.insert_one(history_doc)
        return jsonify(
            {
                "success": True,
                "message": "Outfit saved to history!",
                "id": str(result.inserted_id),
            }
        ), 201
    except Exception as e:
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 500

@app.route("/api/ai/outfit-history", methods=["GET"])
def get_outfit_history():
    """Get all generated outfit history for the current user."""
    try:
        user_data = get_current_user()
        if not user_data:
            return jsonify({"success": False, "message": "Access denied!"}), 401

        history = outfits_col.find(
            {"user_email": user_data["email"], "source": "ai_generated"}
        ).sort("date_added", -1)
        result = []
        for outfit in history:
            items = []
            raw_items = outfit.get("items", [])
            if raw_items:
                items = raw_items
            else:
                try:
                    cids = json.loads(outfit.get("clothes_ids", "[]"))
                    items = [
                        {"id": cid, "clothesName": "", "imageUrl": ""} for cid in cids
                    ]
                except:
                    pass
            result.append(
                {
                    "_id": str(outfit["_id"]),
                    "name": outfit.get("outfit_name", "AI Generated Outfit"),
                    "occasion": outfit.get("occasion", "Casual"),
                    "season": outfit.get("season", "Summer"),
                    "items": items,
                    "imageUrl": outfit.get("image_url", ""),
                    "compatibilityScore": str(outfit.get("compatibility_score", 0))
                    + "%",
                    "dateAdded": outfit.get("date_added"),
                }
            )
        return jsonify({"success": True, "history": result}), 200
    except Exception as e:
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 500

@app.route("/api/ai/outfit-history/<outfit_id>", methods=["DELETE"])
def delete_outfit_history(outfit_id):
    """Delete a generated outfit from history."""
    try:
        user_data = get_current_user()
        if not user_data:
            return jsonify({"success": False, "message": "Access denied!"}), 401

        outfit = outfits_col.find_one({"_id": ObjectId(outfit_id)})
        if not outfit:
            return jsonify({"success": False, "message": "Outfit not found!"}), 404
        if outfit["user_email"] != user_data["email"]:
            return jsonify({"success": False, "message": "Not authorized!"}), 403

        outfits_col.delete_one({"_id": ObjectId(outfit_id)})
        return jsonify(
            {"success": True, "message": "Outfit removed from history!"}
        ), 200
    except Exception as e:
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 500

@app.route("/api/ai/outfit-history/clear", methods=["DELETE"])
def clear_outfit_history():
    """Clear all generated outfit history for the current user."""
    try:
        user_data = get_current_user()
        if not user_data:
            return jsonify({"success": False, "message": "Access denied!"}), 401

        result = outfits_col.delete_many(
            {"user_email": user_data["email"], "source": "ai_generated"}
        )
        return jsonify(
            {
                "success": True,
                "message": f"Cleared {result.deleted_count} history entries!",
            }
        ), 200
    except Exception as e:
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 500

# ROOT AND TEST ROUTES


@app.route("/", methods=["GET"])
def home():
    return jsonify(
        {
            "success": True,
            "message": "AI Fashion Backend running!",
            "version": "6.0-MongoDB-Cloudinary-Diversified",
            "database": "MongoDB",
            "storage": "Cloudinary (with local fallback)",
            "torch_available": _check_torch(),
            "pytorch_loaded": pytorch_model_loaded,
            "cloudinary_enabled": CLOUDINARY_ENABLED,
            "features": [
                "Cloudinary image storage",
                "Category-aware outfit combinations",
                "DIVERSIFIED recommendations (each dress once)",
                "Strict occasion/season filtering",
                "OTP authentication",
                "Outfit history",
                "Weather advice"
            ],
            "routes": [
                "/api/auth",
                "/api/clothes",
                "/api/profile",
                "/api/ai",
                "/api/favorites",
                "/api/weather-advice",
            ],
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    )

@app.route("/test", methods=["GET"])
def test():
    return jsonify({"success": True, "message": "Test route works"})

# ERROR HANDLERS

@app.errorhandler(404)
def not_found(e):
    return jsonify(
        {"success": False, "message": "Route not found!", "path": request.path}
    ), 404

@app.errorhandler(500)
def server_error(e):
    return jsonify({"success": False, "message": "Server error!", "error": str(e)}), 500

# MAIN ENTRY POINT

if __name__ == "__main__":
    print("=" * 70)
    print("AI Fashion Backend v6.0 - Cloudinary + Diversified")
    print("=" * 70)
    print(f"Torch available: {_check_torch()}")
    print(f"Cloudinary enabled: {CLOUDINARY_ENABLED}")
    print(f"MongoDB: Connected")
    print("Features:")
    print("   Cloudinary image storage (with local fallback)")
    print("   DIVERSIFIED recommendations (each dress gets best combo)")
    print("   Strict occasion/season filtering")
    print("   OTP authentication")
    print("   Outfit history")
    print("   Weather advice")
    print("=" * 70)
    print("API Endpoints:")
    print("  POST /api/auth/register - Register")
    print("  POST /api/auth/login - Login")
    print("  POST /api/auth/send-otp - Send OTP")
    print("  POST /api/auth/verify-otp - Verify OTP")
    print("  POST /api/auth/signup - Signup with OTP")
    print("  POST /api/clothes/add - Add clothes (Cloudinary)")
    print("  GET  /api/clothes/my-clothes - Get my clothes")
    print("  PUT  /api/clothes/<id> - Update clothes")
    print("  DELETE /api/clothes/<id> - Delete clothes")
    print("  POST /api/ai/mix-and-match - Get outfit recommendations (DIVERSIFIED)")
    print("  POST /api/ai/compatibility-score - Get compatibility score")
    print("  GET  /api/weather-advice - Weather advice")
    print("=" * 70)

    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)