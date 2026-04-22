from flask import Flask, render_template, request, redirect, url_for, session, jsonify
import pickle
import numpy as np
import pandas as pd
from sklearn import preprocessing
from markupsafe import escape
import json
from pathlib import Path
import os
import time

try:
    import serial  # pyserial
except Exception:  # pragma: no cover
    serial = None

app = Flask(__name__)
app.secret_key = 'Sanno@1974'  # Set a strong secret key

# Load your model once
model = pickle.load(open('model.pkl', 'rb'))

# Feature order used during training (must match `model.py`'s `feature_cols`)
FEATURE_COLS = [
    'Gender', 'family_history', 'work_interfere', 'anonymity', 'leave',
    'mental_health_consequence', 'interest_loss', 'persistent_sadness',
    'panic_attacks', 'self_harm_thoughts', 'appetite_change', 'coworkers',
    'supervisor', 'mental_health_interview', 'phys_health_interview',
    'mental_vs_physical', 'obs_consequence', 'benefits', 'care_options',
    'wellness_program', 'seek_help',
    'blood_sugar_level', 'blood_pressure_level',
]

# Human-friendly explanations for selected features (fallback uses the raw name)
FEATURE_FRIENDLY_NAMES = {
    'family_history': "Family history of mental illness",
    'work_interfere': "Mental health affecting daily performance",
    'benefits': "Availability of mental health benefits",
    'anonymity': "Privacy protection when seeking help",
    'seek_help': "Access to mental health resources",
}

def _friendly_feature_name(feature_name: str) -> str:
    """Return a user-friendly label for a feature."""
    return FEATURE_FRIENDLY_NAMES.get(feature_name, feature_name.replace('_', ' ').title())

def get_top_feature_importances(model, feature_names, top_k: int = 5):
    """
    Return top-k global feature importances for a fitted RandomForestClassifier.
    Output is a list of dicts: {name, label, importance_pct}.
    """
    importances = getattr(model, "feature_importances_", None)
    if importances is None:
        return []

    importances = np.asarray(importances, dtype=float)
    if importances.shape[0] != len(feature_names):
        # Mismatch: avoid showing incorrect explanations
        return []

    # Convert to percentages that sum to ~100.
    importances_pct = importances * 100.0
    top_indices = np.argsort(importances_pct)[::-1][:top_k]

    top_features = []
    for idx in top_indices:
        fname = feature_names[idx]
        top_features.append({
            "name": fname,
            "label": _friendly_feature_name(fname),
            "importance_pct": round(float(importances_pct[idx]), 2),
        })
    return top_features

# Create label encoders by recreating the preprocessing steps
def create_label_encoders():
    """Recreate label encoders using the same preprocessing as model.py"""
    df = pd.read_csv('survey.csv')
    
    # Drop columns (matching model.py)
    df = df.drop(['Timestamp'], axis=1, errors='ignore')
    df = df.drop(['state'], axis=1, errors='ignore')
    df = df.drop(['comments'], axis=1, errors='ignore')
    df = df.drop(
        ['no_employees', 'self_employed', 'remote_work', 'tech_company', 'phys_health_consequence'],
        axis=1,
        errors='ignore',
    )
    for col in (
        'interest_loss',
        'persistent_sadness',
        'panic_attacks',
        'self_harm_thoughts',
        'appetite_change',
    ):
        if col not in df.columns:
            df[col] = 3
    for col, lo, hi in (
        ('blood_sugar_level', 70, 180),
        ('blood_pressure_level', 90, 140),
    ):
        if col not in df.columns:
            rng = np.random.default_rng(42)
            df[col] = rng.integers(lo, hi + 1, size=len(df))
        else:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna((lo + hi) // 2).astype(int)
    df = df.drop(['Country'], axis=1, errors='ignore')
    
    defaultString = 'NaN'
    
    # Handle missing values
    stringFeatures = ['Gender', 'family_history', 'treatment', 'work_interfere',
                     'anonymity', 'leave', 'mental_health_consequence',
                     'coworkers', 'supervisor', 'mental_health_interview', 'phys_health_interview',
                     'mental_vs_physical', 'obs_consequence', 'benefits', 'care_options', 'wellness_program',
                     'seek_help']
    
    for feature in df:
        if feature in stringFeatures:
            df[feature] = df[feature].fillna(defaultString)
    
    # Gender normalization - Vectorized (Pandas 2.x compatible, no inplace=True)
    male_str = ["male", "m", "male-ish", "maile", "mal", "male (cis)", "make", "male ", "man", "msle", "mail", "malr", "cis man", "cis male"]
    female_str = ["cis female", "f", "female", "woman", "femake", "cis-female/femme", "femail"]
    trans_str = ["trans-female", "something kinda male?", "queer/she/they", "non-binary", "nah", "all", "enby", "fluid", "genderqueer", "androgyne", "agender", "male leaning androgynous", "guy (-ish) ^_^", "trans woman", "neuter", "female (trans)", "queer", "ostensibly male, unsure what that really means"]
    
    # Convert Gender to lowercase and map to categories
    df['Gender'] = df['Gender'].str.lower().map(
        lambda x: 'male' if x in male_str
        else 'female' if x in female_str
        else 'trans' if x in trans_str
        else x
    )
    
    # Remove rows with unwanted gender values
    stk_list = ['a little about you', 'p']
    df = df[~df['Gender'].isin(stk_list)]
    
    df['work_interfere'] = df['work_interfere'].replace([defaultString], 'Don\'t know')
    
    # Create label encoders
    label_encoders = {}
    feature_cols = [
        'Gender', 'family_history', 'work_interfere', 'anonymity', 'leave', 'mental_health_consequence',
        'interest_loss', 'persistent_sadness', 'panic_attacks', 'self_harm_thoughts', 'appetite_change',
        'coworkers', 'supervisor', 'mental_health_interview', 'phys_health_interview',
        'mental_vs_physical', 'obs_consequence', 'benefits', 'care_options', 'wellness_program',
        'seek_help',
        'blood_sugar_level', 'blood_pressure_level',
    ]
    
    for feature in feature_cols:
        if feature in df.columns:
            le = preprocessing.LabelEncoder()
            le.fit(df[feature])
            label_encoders[feature] = le
    
    return label_encoders

# Create label encoders once at startup
label_encoders = create_label_encoders()

# Mapping dictionaries for sliders
FREQUENCY_MAPPING = {
    1: 'Never',
    2: 'Rarely',
    3: 'Sometimes',
    4: 'Often'
}

DIFFICULTY_MAPPING = {
    1: 'Very easy',
    2: 'Somewhat easy',
    3: 'Neutral',
    4: 'Somewhat difficult',
    5: 'Very difficult'
}

# Mapping dictionaries for dropdown values to labels
# These are based on LabelEncoder alphabetical sorting of classes
DROPDOWN_MAPPINGS = {
    'Gender': {'0': 'female', '1': 'male', '2': 'trans'},
    'family_history': {'0': 'No', '1': 'Yes'},
    'anonymity': {'0': "Don't know", '1': 'No', '2': 'Yes'},
    'mental_health_consequence': {'0': 'Maybe', '1': 'No', '2': 'Yes'},
    'coworkers': {'0': 'No', '1': 'Some of them', '2': 'Yes'},
    'supervisor': {'0': 'No', '1': 'Some of them', '2': 'Yes'},
    'mental_health_interview': {'0': 'Maybe', '1': 'No', '2': 'Yes'},
    'phys_health_interview': {'0': 'Maybe', '1': 'No', '2': 'Yes'},
    'mental_vs_physical': {'0': "Don't know", '1': 'No', '2': 'Yes'},
    'obs_consequence': {'0': 'No', '1': 'Yes'},
    'benefits': {'0': "Don't know", '1': 'No', '2': 'Yes'},
    'care_options': {'0': 'No', '1': 'Not sure', '2': 'Yes'},
    'wellness_program': {'0': "Don't know", '1': 'No', '2': 'Yes'},
    'seek_help': {'0': "Don't know", '1': 'No', '2': 'Yes'}
}

def encode_int_label(le, raw_value, lo: int, hi: int) -> int:
    """
    Encode an integer vital using the same LabelEncoder as training.
    Clamps to [lo, hi] and maps to the nearest class if the exact value was not seen.
    """
    v = int(round(float(raw_value)))
    v = max(lo, min(hi, v))
    classes = np.asarray(le.classes_)
    if np.any(classes == v):
        return int(le.transform([v])[0])
    nearest = classes[np.argmin(np.abs(classes.astype(float) - v))]
    return int(le.transform([nearest])[0])


def validate_form_data(form) -> list[str]:
    """
    Validate incoming form data from the assessment form.

    Returns a list of human-readable error messages. An empty list means valid.
    This complements frontend validation and prevents crashes or incorrect encoding.
    """

    errors: list[str] = []

    def _require(key: str) -> str | None:
        v = form.get(key, None)
        if v is None or str(v).strip() == "":
            errors.append(f"Missing required field: {key}")
            return None
        return str(v).strip()

    def _validate_int_range(key: str, lo: int, hi: int, required: bool = True) -> None:
        raw = _require(key) if required else form.get(key, None)
        if raw is None:
            return
        raw = str(raw).strip()
        try:
            # strict integer (reject floats like "120.5" or "1e2")
            signless = raw[1:] if raw.startswith(("+", "-")) else raw
            if not signless.isdigit():
                raise ValueError("not an integer")
            val = int(raw)
        except Exception:
            errors.append(f"{key} must be an integer between {lo} and {hi}.")
            return

        if val < lo or val > hi:
            errors.append(f"{key} must be between {lo} and {hi}.")

    def _validate_allowed(key: str, allowed: set[str], required: bool = True) -> None:
        raw = _require(key) if required else form.get(key, None)
        if raw is None:
            return
        raw = str(raw).strip()
        if raw not in allowed:
            errors.append(f"{key} must be one of {sorted(allowed)}.")

    # Numeric vitals (required)
    _validate_int_range("blood_sugar_level", 70, 180, required=True)
    _validate_int_range("blood_pressure_level", 90, 140, required=True)

    # Sliders
    _validate_int_range("work_interfere", 1, 4, required=True)
    _validate_int_range("leave", 1, 5, required=True)

    # Symptom sliders (tolerate older forms that might not include them yet)
    for k in (
        "persistent_sadness",
        "interest_loss",
        "panic_attacks",
        "self_harm_thoughts",
        "appetite_change",
    ):
        _validate_int_range(k, 1, 5, required=False)

    # Dropdowns
    binary_allowed = {"0", "1"}
    three_allowed = {"0", "1", "2"}

    for k in ("family_history", "obs_consequence"):
        _validate_allowed(k, binary_allowed, required=True)

    for k in (
        "Gender",
        "anonymity",
        "mental_health_consequence",
        "coworkers",
        "supervisor",
        "mental_health_interview",
        "phys_health_interview",
        "mental_vs_physical",
        "benefits",
        "care_options",
        "wellness_program",
        "seek_help",
    ):
        _validate_allowed(k, three_allowed, required=True)

    return errors


def get_label_from_encoded_value(feature_name, encoded_value):
    """Convert encoded integer to label using label encoder classes"""
    try:
        le = label_encoders[feature_name]
        classes = le.classes_  # Classes are in LabelEncoder's sorted order
        encoded_int = int(encoded_value)
        if 0 <= encoded_int < len(classes):
            return classes[encoded_int]
    except (ValueError, IndexError, KeyError, TypeError):
        # If conversion fails, try explicit mapping as fallback
        if feature_name in DROPDOWN_MAPPINGS and encoded_value in DROPDOWN_MAPPINGS[feature_name]:
            return DROPDOWN_MAPPINGS[feature_name][encoded_value]
    
    # If all else fails, return as is (might already be a label)
    return encoded_value

@app.route("/", methods=["GET"])
def home():
    return redirect(url_for("login"))

@app.route("/index", methods=["GET"])
def index():
    if "username" not in session:
        return redirect(url_for("login"))
    return render_template("index.html")

@app.route("/accuracy", methods=["GET"])
def accuracy():
    metrics_path = Path(__file__).with_name("metrics.json")
    metrics = None
    if metrics_path.exists():
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception:
            metrics = None

    holdout = (metrics or {}).get("holdout", {})
    cv = (metrics or {}).get("cross_validation", {})

    accuracy_pct = None
    if "accuracy" in holdout:
        try:
            accuracy_pct = float(holdout["accuracy"]) * 100.0
        except Exception:
            accuracy_pct = None

    return render_template(
        "accuracy.html",
        metrics=metrics,
        holdout=holdout,
        cv=cv,
        accuracy_pct=accuracy_pct,
    )


def read_sensor_data(
    port: str = "COM3",
    baud: int = 9600,
    duration_s: float = 5.0,
    target_readings: int = 30,
) -> int:
    """
    Read pulse sensor values from Arduino over serial and convert to BP-like value.

    - Collect readings for ~5 seconds (or until target_readings are collected)
    - Ignore empty/invalid lines
    - Average valid readings
    - Map to BP range with: bp = int(90 + (avg / 1023) * 50)
    - Clamp result to [90, 140]
    """
    if serial is None:
        raise RuntimeError("pyserial is not installed")

    readings: list[float] = []
    with serial.Serial(port, baudrate=baud, timeout=0.5) as ser:
        # Brief warm-up after opening serial (Arduino reset behavior).
        time.sleep(0.8)
        end = time.time() + duration_s
        while time.time() < end and len(readings) < target_readings:
            line = ser.readline().decode("utf-8", errors="ignore").strip()
            if not line:
                continue
            try:
                val = float(line)
            except Exception:
                continue
            # Expected analog range from Arduino UNO ADC.
            if 0.0 <= val <= 1023.0:
                readings.append(val)

    if not readings:
        raise RuntimeError("No valid sensor readings received")

    avg = sum(readings) / len(readings)
    bp = int(90 + (avg / 1023.0) * 50)
    return int(max(90, min(140, bp)))


@app.route("/get_bp", methods=["GET"])
def get_bp():
    """
    Read blood pressure-like readings from an Arduino over serial.

    Expected Arduino output: one numeric reading per line (e.g., "512" or "118").
    We collect readings for ~5 seconds, average them, and map to [90, 140].
    Returns JSON: {"bp": <int>}.
    """
    if "username" not in session:
        return jsonify({"error": "Unauthorized"}), 401

    try:
        bp = read_sensor_data(
            port=os.getenv("BP_SERIAL_PORT", "COM3"),
            baud=int(os.getenv("BP_SERIAL_BAUD", "9600")),
            duration_s=float(os.getenv("BP_MEASURE_SECONDS", "5")),
            target_readings=int(os.getenv("BP_TARGET_READINGS", "30")),
        )
        return jsonify({"bp": bp})
    except Exception as e:
        # Keep endpoint resilient for demo usage when sensor/port is unavailable.
        return jsonify({"error": f"Sensor measurement failed: {e}"}), 503

@app.route("/predict", methods=["POST"])
def predict():
    if request.method == "POST":
        errors = validate_form_data(request.form)
        if errors:
            items = "\n".join(f"<li>{escape(e)}</li>" for e in errors)
            return (f"<h3>Invalid input</h3><ul>{items}</ul>", 400)

        # Get form values
        Gender_val = request.form["Gender"]
        family_history_val = request.form["family_history"]
        work_interfere_slider = request.form["work_interfere"]  # Slider value (1-4)
        anonymity_val = request.form["anonymity"]
        leave_slider = request.form["leave"]  # Slider value (1-5)
        mental_health_consequence_val = request.form["mental_health_consequence"]
        persistent_sadness_slider = request.form.get("persistent_sadness", "3")  # Slider value (1-5)
        interest_loss_slider = request.form.get("interest_loss", "3")  # Slider value (1-5)
        panic_attacks_slider = request.form.get("panic_attacks", "3")  # Slider value (1-5)
        self_harm_thoughts_slider = request.form.get("self_harm_thoughts", "3")  # Slider value (1-5)
        appetite_change_slider = request.form.get("appetite_change", "3")  # Slider value (1-5)
        coworkers_val = request.form["coworkers"]
        supervisor_val = request.form["supervisor"]
        mental_health_interview_val = request.form["mental_health_interview"]
        phys_health_interview_val = request.form["phys_health_interview"]
        mental_vs_physical_val = request.form["mental_vs_physical"]
        obs_consequence_val = request.form["obs_consequence"]
        benefits_val = request.form["benefits"]
        care_options_val = request.form["care_options"]
        wellness_program_val = request.form["wellness_program"]
        seek_help_val = request.form["seek_help"]
        blood_sugar_level_val = request.form["blood_sugar_level"]
        blood_pressure_level_val = request.form["blood_pressure_level"]

        # Map slider values to labels
        work_interfere_label = FREQUENCY_MAPPING[int(work_interfere_slider)]
        leave_label = DIFFICULTY_MAPPING[int(leave_slider)]
        persistent_sadness_label = DIFFICULTY_MAPPING[int(persistent_sadness_slider)]
        interest_loss_label = DIFFICULTY_MAPPING[int(interest_loss_slider)]
        panic_attacks_label = DIFFICULTY_MAPPING[int(panic_attacks_slider)]
        self_harm_thoughts_label = DIFFICULTY_MAPPING[int(self_harm_thoughts_slider)]
        appetite_change_label = DIFFICULTY_MAPPING[int(appetite_change_slider)]
        
        # Convert dropdown encoded values to labels, then encode all using LabelEncoder
        try:
            # Convert dropdown values (which are encoded integers as strings) to labels
            Gender_label = get_label_from_encoded_value('Gender', Gender_val)
            family_history_label = get_label_from_encoded_value('family_history', family_history_val)
            anonymity_label = get_label_from_encoded_value('anonymity', anonymity_val)
            mental_health_consequence_label = get_label_from_encoded_value('mental_health_consequence', mental_health_consequence_val)
            coworkers_label = get_label_from_encoded_value('coworkers', coworkers_val)
            supervisor_label = get_label_from_encoded_value('supervisor', supervisor_val)
            mental_health_interview_label = get_label_from_encoded_value('mental_health_interview', mental_health_interview_val)
            phys_health_interview_label = get_label_from_encoded_value('phys_health_interview', phys_health_interview_val)
            mental_vs_physical_label = get_label_from_encoded_value('mental_vs_physical', mental_vs_physical_val)
            obs_consequence_label = get_label_from_encoded_value('obs_consequence', obs_consequence_val)
            benefits_label = get_label_from_encoded_value('benefits', benefits_val)
            care_options_label = get_label_from_encoded_value('care_options', care_options_val)
            wellness_program_label = get_label_from_encoded_value('wellness_program', wellness_program_val)
            seek_help_label = get_label_from_encoded_value('seek_help', seek_help_val)
            
            # Encode all labels using label encoders
            Gender_encoded = label_encoders['Gender'].transform([Gender_label])[0]
            family_history_encoded = label_encoders['family_history'].transform([family_history_label])[0]
            work_interfere_encoded = label_encoders['work_interfere'].transform([work_interfere_label])[0]
            anonymity_encoded = label_encoders['anonymity'].transform([anonymity_label])[0]
            leave_encoded = label_encoders['leave'].transform([leave_label])[0]
            mental_health_consequence_encoded = label_encoders['mental_health_consequence'].transform([mental_health_consequence_label])[0]
            persistent_sadness_encoded = label_encoders['persistent_sadness'].transform([int(persistent_sadness_slider)])[0]
            interest_loss_encoded = label_encoders['interest_loss'].transform([int(interest_loss_slider)])[0]
            panic_attacks_encoded = label_encoders['panic_attacks'].transform([int(panic_attacks_slider)])[0]
            self_harm_thoughts_encoded = label_encoders['self_harm_thoughts'].transform([int(self_harm_thoughts_slider)])[0]
            appetite_change_encoded = label_encoders['appetite_change'].transform([int(appetite_change_slider)])[0]
            coworkers_encoded = label_encoders['coworkers'].transform([coworkers_label])[0]
            supervisor_encoded = label_encoders['supervisor'].transform([supervisor_label])[0]
            mental_health_interview_encoded = label_encoders['mental_health_interview'].transform([mental_health_interview_label])[0]
            phys_health_interview_encoded = label_encoders['phys_health_interview'].transform([phys_health_interview_label])[0]
            mental_vs_physical_encoded = label_encoders['mental_vs_physical'].transform([mental_vs_physical_label])[0]
            obs_consequence_encoded = label_encoders['obs_consequence'].transform([obs_consequence_label])[0]
            benefits_encoded = label_encoders['benefits'].transform([benefits_label])[0]
            care_options_encoded = label_encoders['care_options'].transform([care_options_label])[0]
            wellness_program_encoded = label_encoders['wellness_program'].transform([wellness_program_label])[0]
            seek_help_encoded = label_encoders['seek_help'].transform([seek_help_label])[0]
            blood_sugar_encoded = encode_int_label(
                label_encoders['blood_sugar_level'], blood_sugar_level_val, 70, 180
            )
            blood_pressure_encoded = encode_int_label(
                label_encoders['blood_pressure_level'], blood_pressure_level_val, 90, 140
            )
        except Exception as e:
            # Fallback to old method if encoding fails
            import traceback
            return f"Error encoding values: {str(e)}\n{traceback.format_exc()}", 400

        # Create array in the same order as FEATURE_COLS / training `feature_cols`
        arr = np.array([[
            Gender_encoded, family_history_encoded, work_interfere_encoded, anonymity_encoded,
            leave_encoded, mental_health_consequence_encoded, persistent_sadness_encoded,
            interest_loss_encoded, panic_attacks_encoded, self_harm_thoughts_encoded,
            appetite_change_encoded, coworkers_encoded, supervisor_encoded,
            mental_health_interview_encoded, phys_health_interview_encoded,
            mental_vs_physical_encoded, obs_consequence_encoded, benefits_encoded, care_options_encoded,
            wellness_program_encoded, seek_help_encoded,
            blood_sugar_encoded, blood_pressure_encoded,
        ]])
        
        pred = model.predict(arr)
        pred_value = int(pred[0])  # Extract scalar value from numpy array
        # Stress score (0–100) derived from predicted probability for class 1.
        # This provides a more intuitive severity signal than the binary output.
        probability = None
        try:
            if hasattr(model, "predict_proba"):
                probability = float(model.predict_proba(arr)[0][1])
        except Exception:
            probability = None

        if probability is None or not np.isfinite(probability):
            stress_score = None
            risk_level = None
        else:
            stress_score = int(max(0.0, min(1.0, probability)) * 100)
            if stress_score <= 29:
                risk_level = "Low"
            elif stress_score <= 69:
                risk_level = "Moderate"
            else:
                risk_level = "High"

        top_features = get_top_feature_importances(model, FEATURE_COLS, top_k=5)
        return render_template(
            "predict.html",
            prediction=pred_value,
            top_features=top_features,
            stress_score=stress_score,
            risk_level=risk_level,
        )

@app.route("/login", methods=["GET", "POST"])
def login():
    message = ""
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]
        users = pd.read_csv("user.csv")
        if ((users["username"] == username) & (users["password"] == password)).any():
            session["username"] = username
            return redirect(url_for("index"))
        else:
            message = "Invalid username or password"
    return render_template("login.html", message=message)

@app.route("/logout")
def logout():
    session.pop("username", None)
    return redirect(url_for("login"))


if __name__ == "__main__":
    app.run(debug=True)
