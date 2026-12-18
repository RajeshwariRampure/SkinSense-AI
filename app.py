import json
import base64
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, UnidentifiedImageError


# =========================================================
# PAGE CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="SkinSense AI | Skin Awareness Assistant",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "skinsense_model_new.keras"
CLASS_PATH = BASE_DIR / "class_names.json"
IMAGE_SIZE = (224, 224)

# =========================================================
# PROFESSIONAL VISUAL THEME
# =========================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700&display=swap');

    :root {
        --ink: #35283a;
        --muted: #766b7b;
        --pink: #c77ba8;
        --purple: #8d79b8;
        --line: #eadfea;
        --surface: #ffffff;
        --soft: #fbf6fb;
    }

    .stApp {
        background: linear-gradient(135deg, #fff9fc 0%, #f8f5fc 55%, #fffafd 100%);
        color: var(--ink);
        font-family: 'DM Sans', sans-serif;
    }

    [data-testid="stHeader"] { background: rgba(255,255,255,0); }
    .block-container {
        max-width: 1180px;
        padding-top: 2rem;
        padding-bottom: 2.5rem;
    }

    h1, h2, h3 {
        color: #59445f !important;
        font-family: 'Playfair Display', serif !important;
        letter-spacing: -0.02em;
    }
    p, li, label, .stMarkdown { color: var(--muted); }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #f8edf4 0%, #f0ebf8 100%);
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #715d75;
    }
    [data-testid="stSidebar"] h1 {
        color: #79547d !important;
        font-family: 'Playfair Display', serif !important;
    }

    .hero {
        padding: 2.2rem 2.4rem;
        border: 1px solid #edddea;
        border-radius: 26px;
        background: linear-gradient(115deg, #f8e7f0 0%, #f0eafb 58%, #fff5f9 100%);
        box-shadow: 0 12px 34px rgba(117, 78, 120, .07);
        margin-bottom: 1.5rem;
    }
    .eyebrow {
        color: #986c91;
        text-transform: uppercase;
        letter-spacing: .14em;
        font-size: .74rem;
        font-weight: 700;
        margin-bottom: .65rem;
    }
    .hero-title {
        color: #553e5d;
        font-family: 'Playfair Display', serif;
        font-size: clamp(2rem, 4vw, 3.1rem);
        line-height: 1.12;
        margin: 0 0 .75rem 0;
    }
    .hero-copy {
        color: #725e77;
        font-size: 1.02rem;
        max-width: 720px;
        line-height: 1.7;
        margin-bottom: .3rem;
    }
    .section-kicker {
        color: #a06d94;
        font-size: .76rem;
        font-weight: 700;
        letter-spacing: .13em;
        text-transform: uppercase;
        margin-bottom: .25rem;
    }
    .soft-card {
        background: rgba(255,255,255,.92);
        border: 1px solid var(--line);
        border-radius: 20px;
        padding: 1.2rem 1.25rem;
        box-shadow: 0 7px 24px rgba(92, 63, 100, .045);
        min-height: 145px;
    }
    .soft-card h3 {
        font-family: 'DM Sans', sans-serif !important;
        font-size: 1.02rem;
        margin: .45rem 0 .35rem 0;
        color: #624b68 !important;
    }
    .soft-card p {
        font-size: .91rem;
        line-height: 1.55;
        margin: 0;
    }
    .card-icon { font-size: 1.55rem; }
    .result-panel {
        background: #fff;
        border: 1px solid #eaddea;
        border-radius: 22px;
        padding: 1.5rem;
        box-shadow: 0 10px 30px rgba(92, 63, 100, .07);
    }
    .result-label {
        color: #98718f;
        text-transform: uppercase;
        letter-spacing: .12em;
        font-size: .72rem;
        font-weight: 700;
    }
    .result-name {
        color: #5d4664;
        font-family: 'Playfair Display', serif;
        font-size: 2rem;
        font-weight: 600;
        margin: .25rem 0 .8rem 0;
    }
    .pill {
        display: inline-block;
        padding: .35rem .7rem;
        border-radius: 999px;
        background: #f7edf5;
        color: #805d7d;
        font-size: .8rem;
        font-weight: 600;
        margin: .15rem .25rem .15rem 0;
    }
    .note {
        border-left: 4px solid #bd8bb1;
        background: #fbf5fa;
        padding: .85rem 1rem;
        border-radius: 0 12px 12px 0;
        color: #6f5c72;
        line-height: 1.6;
    }
    .footer {
        text-align: center;
        color: #9b879d;
        border-top: 1px solid #eee3ee;
        margin-top: 2.5rem;
        padding: 1.2rem .5rem .2rem .5rem;
        font-size: .82rem;
    }

    .stButton > button {
        background: linear-gradient(100deg, #c77ba8, #927dbb);
        color: white;
        border: 0;
        border-radius: 13px;
        min-height: 2.8rem;
        padding: .55rem 1.3rem;
        font-weight: 700;
        transition: .2s ease;
    }
    .stButton > button:hover {
        background: linear-gradient(100deg, #b96b9b, #8069ae);
        color: white;
        border: 0;
        box-shadow: 0 6px 16px rgba(146, 105, 164, .2);
    }
    [data-testid="stFileUploader"] {
        background: #fff;
        border: 1.5px dashed #d9b6d2;
        border-radius: 17px;
        padding: .7rem;
    }
    div[data-baseweb="select"] > div,
    .stMultiSelect [data-baseweb="select"] > div {
        border-radius: 12px;
        background: #fff;
    }
    [data-testid="stMetric"] {
        background: white;
        border: 1px solid var(--line);
        border-radius: 17px;
        padding: 1rem;
        box-shadow: 0 5px 18px rgba(92, 63, 100, .04);
    }
    hr { border-color: #eee3ee; }
    @media (max-width: 700px) {
        .block-container { padding: 1rem .85rem 2rem .85rem; }
        .hero { padding: 1.45rem; border-radius: 20px; }
        .result-panel { padding: 1.1rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)



# =========================================================
# CATEGORY CARD ILLUSTRATIONS AND LEARNING CONTENT
# =========================================================
CATEGORY_DETAILS = {
    "Eczema": {
        "icon": "🌷",
        "short": "Dry, itchy and irritated skin.",
        "what": "Eczema is a condition that can make the skin dry, itchy and inflamed. It may come and go over time.",
        "symptoms": ["Dry or rough skin", "Itching", "Redness or darker irritated patches", "Cracked or sensitive skin"],
        "causes": ["A weakened skin barrier", "Irritants such as harsh soaps", "Weather changes or dry air", "Individual triggers such as some fabrics or products"],
        "care": ["Use a gentle, fragrance-free moisturiser.", "Avoid harsh soaps and very hot water.", "Keep the skin moisturised and avoid scratching."],
        "precautions": ["Notice and avoid products that irritate your skin.", "Choose gentle skin-care products.", "Seek medical advice if symptoms are persistent or severe."]
    },
    "Psoriasis": {
        "icon": "🌸",
        "short": "Raised, dry or scaly skin patches.",
        "what": "Psoriasis is a long-term inflammatory skin condition. It can cause raised patches with dry or flaky scales.",
        "symptoms": ["Raised or thickened patches", "Dry, flaky or silvery-looking scales", "Itching or soreness", "Patches that may appear on different body areas"],
        "causes": ["Immune-system activity plays a role", "Family history can increase likelihood", "Some infections, stress or skin injuries may trigger flare-ups"],
        "care": ["Keep the skin moisturised.", "Use gentle skin-care products.", "Follow a dermatologist's advice for treatment."],
        "precautions": ["Avoid picking or scratching skin patches.", "Notice and avoid personal skin irritants.", "Consult a dermatologist for an appropriate assessment."]
    },
    "Ringworm": {
        "icon": "🌺",
        "short": "A fungal infection that may form a ring-shaped rash.",
        "what": "Ringworm is a common fungal skin infection. Despite its name, it is caused by a fungus, not a worm.",
        "symptoms": ["Itchy rash", "Ring-shaped or circular patch", "Scaly or raised outer edge", "Rash may spread to nearby skin"],
        "causes": ["Contact with an infected person or animal", "Sharing towels, clothing or personal items", "Contact with contaminated surfaces"],
        "care": ["Keep the affected area clean and dry.", "Ask a healthcare professional about suitable antifungal treatment.", "Wash towels and clothing regularly."],
        "precautions": ["Do not share towels, clothing or personal items.", "Avoid scratching the affected area.", "Wash your hands after touching the rash."]
    },
    "Hives": {
        "icon": "🦋",
        "short": "Raised, itchy welts that can appear suddenly.",
        "what": "Hives (urticaria) are raised, itchy welts that may appear suddenly. Individual welts often change shape or fade and reappear.",
        "symptoms": ["Raised itchy bumps or welts", "Redness or skin-coloured swelling", "Welts that change shape or location", "Symptoms that may come and go"],
        "causes": ["Some foods or medicines", "Infections", "Heat, cold, pressure or exercise", "Sometimes the trigger is not identified"],
        "care": ["A cool compress may help soothe the skin.", "Avoid triggers you already know about.", "Seek medical advice if hives persist or recur."],
        "precautions": ["Avoid scratching the affected area.", "Note possible triggers and when symptoms occur.", "Seek medical advice if symptoms worsen."]
    }
}

# Simple, non-graphic educational illustrations are embedded in the app,
# so the category images also work after deployment without extra image files.
CATEGORY_SVGS = {
    "Eczema": """<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 480 260'><rect width='480' height='260' rx='24' fill='#f9eaf1'/><circle cx='240' cy='125' r='88' fill='#f2c7b7'/><path d='M170 115c18-28 35-20 47-6s24 10 35-5 29-10 42 7 22 14 35-2' fill='none' stroke='#c87579' stroke-width='13' stroke-linecap='round'/><path d='M180 155c18-12 27 8 43-2s25-12 38 0 25 8 40-4' fill='none' stroke='#d78a8a' stroke-width='9' stroke-linecap='round'/><circle cx='193' cy='88' r='7' fill='#c87579'/><circle cx='287' cy='178' r='6' fill='#c87579'/><path d='M92 55l8 14 16 2-12 11 3 16-15-8-14 8 3-16-12-11 16-2z' fill='#d69bbd'/><path d='M365 55l7 12 14 2-10 10 2 14-13-7-12 7 2-14-10-10 14-2z' fill='#b9a8d8'/><text x='240' y='238' text-anchor='middle' font-family='Arial' font-size='17' fill='#77556f'>Dry &amp; irritated skin</text></svg>""",
    "Psoriasis": """<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 480 260'><rect width='480' height='260' rx='24' fill='#f0ebfa'/><circle cx='240' cy='122' r='88' fill='#e8bda9'/><path d='M168 103q25-35 50-10t45-4q25-20 50 5t35 0v58q-30 20-55 0t-48 8q-28 18-52-5t-25 0z' fill='#bd9b9b'/><path d='M181 111l20-10 15 12 19-13 17 12 20-10 19 13 18-7' fill='none' stroke='#fff4e9' stroke-width='7' stroke-linecap='round'/><path d='M190 145l17-8 18 9 18-8 20 8 20-8 18 8' fill='none' stroke='#f7e8dc' stroke-width='6' stroke-linecap='round'/><circle cx='100' cy='68' r='17' fill='#d8c9e9'/><circle cx='370' cy='180' r='22' fill='#d8c9e9'/><text x='240' y='238' text-anchor='middle' font-family='Arial' font-size='17' fill='#705c88'>Scaly skin patches</text></svg>""",
    "Ringworm": """<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 480 260'><rect width='480' height='260' rx='24' fill='#fff0e8'/><circle cx='240' cy='122' r='88' fill='#edc5b1'/><circle cx='240' cy='120' r='49' fill='none' stroke='#c87969' stroke-width='17'/><circle cx='240' cy='120' r='29' fill='#edc5b1'/><path d='M207 83q18-17 38-12M279 151q-17 19-39 15' fill='none' stroke='#f8e6d9' stroke-width='7' stroke-linecap='round'/><circle cx='105' cy='72' r='12' fill='#e9b49e'/><circle cx='365' cy='168' r='17' fill='#e9b49e'/><text x='240' y='238' text-anchor='middle' font-family='Arial' font-size='17' fill='#916456'>Ring-shaped rash</text></svg>""",
    "Hives": """<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 480 260'><rect width='480' height='260' rx='24' fill='#eaf4f3'/><circle cx='240' cy='122' r='88' fill='#edc5b1'/><ellipse cx='198' cy='104' rx='24' ry='16' fill='#d98c87'/><ellipse cx='254' cy='87' rx='30' ry='19' fill='#d98c87'/><ellipse cx='291' cy='135' rx='25' ry='17' fill='#d98c87'/><ellipse cx='222' cy='157' rx='29' ry='18' fill='#d98c87'/><ellipse cx='260' cy='117' rx='17' ry='11' fill='#e8a6a0'/><circle cx='102' cy='68' r='15' fill='#b7d6d1'/><circle cx='370' cy='176' r='20' fill='#b7d6d1'/><text x='240' y='238' text-anchor='middle' font-family='Arial' font-size='17' fill='#5f817d'>Raised itchy welts</text></svg>"""
}

def show_category_image(name: str):
    svg = CATEGORY_SVGS[name]
    encoded = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    st.markdown(
        f"""<img src="data:image/svg+xml;base64,{encoded}"
        alt="{name} educational illustration"
        style="width:100%;height:auto;display:block;border-radius:18px;" />""",
        unsafe_allow_html=True,
    )



# =========================================================
# ACCOUNT LOGIN AND MONGODB PATIENT HISTORY
# =========================================================
import hashlib
import hmac
import secrets
from datetime import datetime, timezone
from pymongo import MongoClient
from pymongo.errors import DuplicateKeyError, PyMongoError


def hash_password(password: str, salt: str | None = None):
    """Create a salted PBKDF2 password hash; never store plain-text passwords."""
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), bytes.fromhex(salt), 310_000
    ).hex()
    return salt, digest


def verify_password(password: str, salt: str, stored_hash: str) -> bool:
    _, candidate = hash_password(password, salt)
    return hmac.compare_digest(candidate, stored_hash)


@st.cache_resource(show_spinner=False)
def get_database(mongodb_uri: str):
    client = MongoClient(mongodb_uri, serverSelectionTimeoutMS=7000)
    client.admin.command("ping")
    database = client["skinsense_ai"]
    database["users"].create_index("email", unique=True)
    database["reports"].create_index([("user_email", 1), ("created_at", -1)])
    return database


def show_account_page(database):
    st.markdown(
        """
        <section class="hero">
            <div class="eyebrow">Your private workspace</div>
            <div class="hero-title">Welcome to SkinSense AI</div>
            <div class="hero-copy">
                Sign in to use the skin assessment tool and keep a private
                record of your previous assessment results.
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    login_tab, signup_tab = st.tabs(["Login", "Create account"])

    with login_tab:
        with st.form("login_form"):
            email = st.text_input("Email address", key="login_email").strip().lower()
            password = st.text_input("Password", type="password", key="login_password")
            login_clicked = st.form_submit_button("Login", use_container_width=True)

        if login_clicked:
            if not email or not password:
                st.warning("Please enter your email address and password.")
            else:
                user = database["users"].find_one({"email": email})
                if user and verify_password(
                    password, user["password_salt"], user["password_hash"]
                ):
                    st.session_state["authenticated"] = True
                    st.session_state["user_email"] = email
                    st.success("Login successful.")
                    st.rerun()
                else:
                    st.error("Email address or password is incorrect.")

    with signup_tab:
        with st.form("signup_form"):
            new_email = st.text_input("Email address", key="signup_email").strip().lower()
            new_password = st.text_input(
                "Create password (at least 8 characters)",
                type="password",
                key="signup_password",
            )
            confirm_password = st.text_input(
                "Confirm password", type="password", key="signup_confirm"
            )
            signup_clicked = st.form_submit_button(
                "Create account", use_container_width=True
            )

        if signup_clicked:
            if not new_email or "@" not in new_email or "." not in new_email.split("@")[-1]:
                st.warning("Please enter a valid email address.")
            elif len(new_password) < 8:
                st.warning("Password must contain at least 8 characters.")
            elif new_password != confirm_password:
                st.warning("The passwords do not match.")
            else:
                salt, password_hash = hash_password(new_password)
                try:
                    database["users"].insert_one(
                        {
                            "email": new_email,
                            "password_salt": salt,
                            "password_hash": password_hash,
                            "created_at": datetime.now(timezone.utc),
                        }
                    )
                    st.success("Account created. Please open the Login tab to sign in.")
                except DuplicateKeyError:
                    st.error("An account with this email address already exists.")
                except PyMongoError:
                    st.error("Account could not be created. Please try again later.")

    st.caption(
        "Privacy note: assessment history stores the result, selected symptoms, "
        "duration and date. Uploaded skin images are not saved."
    )


def save_assessment(database, user_email, disease, confidence, symptoms, duration):
    database["reports"].insert_one(
        {
            "user_email": user_email,
            "condition": str(disease),
            "confidence": float(confidence),
            "symptoms": list(symptoms),
            "duration": str(duration),
            "created_at": datetime.now(timezone.utc),
        }
    )


def show_patient_history(database, user_email):
    st.markdown("## Patient History")
    st.write("Your previous assessment reports are shown here.")

    reports = list(
        database["reports"]
        .find({"user_email": user_email})
        .sort("created_at", -1)
        .limit(100)
    )

    if not reports:
        st.info("No saved assessment reports yet. Complete an assessment to see it here.")
        return

    st.caption(f"Showing {len(reports)} recent report(s).")
    for report in reports:
        report_id = str(report["_id"])
        created = report.get("created_at")
        if created:
            date_text = created.strftime("%d %b %Y, %I:%M %p UTC")
        else:
            date_text = "Date unavailable"

        with st.container(border=True):
            st.markdown(f"### {report.get('condition', 'Assessment')}")
            st.caption(date_text)
            st.write(f"**Model confidence score:** {report.get('confidence', 0):.1f}%")
            st.write(f"**Symptoms:** {', '.join(report.get('symptoms', [])) or 'Not recorded'}")
            st.write(f"**Duration:** {report.get('duration', 'Not recorded')}")
            if st.button("Delete this report", key=f"delete_report_{report_id}"):
                database["reports"].delete_one(
                    {"_id": report["_id"], "user_email": user_email}
                )
                st.success("Report deleted.")
                st.rerun()

    st.caption(
        "These are experimental model outputs for awareness only, not medical diagnoses."
    )


# Connect to MongoDB Atlas using Streamlit secrets.
try:
    MONGODB_URI = st.secrets["MONGODB_URI"]
except Exception:
    st.error("MongoDB connection is not configured yet.")
    st.info(
        "Before using Login/Signup, add MONGODB_URI in Streamlit Cloud → "
        "App settings → Secrets. Do not put your database password in this code "
        "or share it in chat."
    )
    st.stop()

try:
    db = get_database(MONGODB_URI)
except Exception:
    st.error("Could not connect to the SkinSense AI database.")
    st.info(
        "Check the MongoDB Atlas connection string and Network Access settings, "
        "then restart the Streamlit app."
    )
    st.stop()

if not st.session_state.get("authenticated"):
    show_account_page(db)
    st.stop()

CURRENT_USER_EMAIL = st.session_state["user_email"]


# =========================================================
# MODEL AND CLASS LABELS
# =========================================================
@st.cache_resource(show_spinner="Loading SkinSense AI model...")
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}. "
            "Please check the model folder and file name."
        )
    return tf.keras.models.load_model(str(MODEL_PATH), compile=False)


@st.cache_data
def load_classes():
    if not CLASS_PATH.exists():
        raise FileNotFoundError(
            f"Class names file not found: {CLASS_PATH}. "
            "Please keep class_names.json beside app.py."
        )
    with open(CLASS_PATH, "r", encoding="utf-8") as file:
        names = json.load(file)

    if not isinstance(names, list) or len(names) != 4:
        raise ValueError(
            "class_names.json must contain a list of the four trained class names."
        )
    return names


try:
    model = load_model()
    class_names = load_classes()
except Exception as exc:
    st.error("SkinSense AI could not start because a required project file is missing or invalid.")
    st.code(str(exc))
    st.stop()


# =========================================================
# SKIN CONDITION INFORMATION
# =========================================================
CARE_INFO = {
    "Eczema": {
        "display": "Eczema",
        "summary": "Eczema may cause dry, itchy and inflamed areas of skin.",
        "care": [
            "Use a gentle, fragrance-free moisturiser.",
            "Avoid harsh soaps and very hot water.",
            "Keep the skin moisturised and avoid scratching.",
        ],
        "precautions": [
            "Notice and avoid products that irritate your skin.",
            "Choose gentle skin-care products.",
            "Seek medical advice if symptoms are persistent or severe.",
        ],
    },
    "Psoriasis": {
        "display": "Psoriasis",
        "summary": "Psoriasis may cause raised, dry or scaly patches on the skin.",
        "care": [
            "Keep the skin moisturised.",
            "Use gentle skin-care products.",
            "Follow a dermatologist's advice for treatment.",
        ],
        "precautions": [
            "Avoid picking or scratching skin patches.",
            "Notice and avoid personal skin irritants.",
            "Consult a dermatologist for an appropriate assessment.",
        ],
    },
    "Ringworm": {
        "display": "Ringworm",
        "summary": "Ringworm is a fungal infection that can cause an itchy, ring-shaped rash.",
        "care": [
            "Keep the affected area clean and dry.",
            "Ask a healthcare professional about suitable antifungal treatment.",
            "Wash towels and clothing regularly.",
        ],
        "precautions": [
            "Do not share towels, clothing or personal items.",
            "Avoid scratching the affected area.",
            "Wash your hands after touching the rash.",
        ],
    },
    "urticaria_hives": {
        "display": "Hives",
        "summary": "Hives are raised, itchy welts that may appear suddenly on the skin.",
        "care": [
            "A cool compress may help soothe the skin.",
            "Avoid triggers you already know about.",
            "Seek medical advice if hives persist or recur.",
        ],
        "precautions": [
            "Avoid scratching the affected area.",
            "Note possible triggers and when symptoms occur.",
            "Seek medical advice if symptoms worsen.",
        ],
    },
    "Hives": {
        "display": "Hives",
        "summary": "Hives are raised, itchy welts that may appear suddenly on the skin.",
        "care": [
            "A cool compress may help soothe the skin.",
            "Avoid triggers you already know about.",
            "Seek medical advice if hives persist or recur.",
        ],
        "precautions": [
            "Avoid scratching the affected area.",
            "Note possible triggers and when symptoms occur.",
            "Seek medical advice if symptoms worsen.",
        ],
    },
}


def predict_image(image: Image.Image):
    """Run the trained four-class model on one uploaded image."""
    resized = image.convert("RGB").resize(IMAGE_SIZE)
    image_array = np.asarray(resized, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)

    predictions = model.predict(image_array, verbose=0)
    scores = np.asarray(predictions[0], dtype=np.float64)

    if scores.shape[0] != len(class_names):
        raise ValueError(
            "The model output count does not match class_names.json. "
            "Please check the class order used during training."
        )

    index = int(np.argmax(scores))
    return class_names[index], float(scores[index] * 100)


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================
if "page_nav" not in st.session_state:
    st.session_state["page_nav"] = "Home"

with st.sidebar:
    st.markdown("# 🌸 SkinSense AI")
    st.caption("Skin awareness, made approachable")
    st.markdown("---")
    page = st.radio(
        "NAVIGATION",
        ["Home", "Skin Assessment", "Patient History", "About Project"],
        key="page_nav",
        label_visibility="visible",
    )
    st.markdown("---")
    st.caption(f"Signed in as: {CURRENT_USER_EMAIL}")
    if st.button("Logout", use_container_width=True):
        st.session_state.pop("authenticated", None)
        st.session_state.pop("user_email", None)
        st.session_state["page_nav"] = "Home"
        st.rerun()
    st.markdown("---")
    st.markdown("**A thoughtful first step towards skin awareness.**")
    st.caption("Educational project • Not a medical diagnosis")


# =========================================================
# HOME
# =========================================================
if page == "Home":
    st.markdown(
        """
        <section class="hero">
            <div class="eyebrow">AI-powered skin awareness</div>
            <div class="hero-title">Understand your skin.<br>Care with confidence.</div>
            <div class="hero-copy">
                Welcome to SkinSense AI — an educational tool that explores
                four skin-condition categories from an uploaded image and
                shares simple skin-care awareness information.
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    selected_category = st.session_state.get("selected_category")

    if selected_category in CATEGORY_DETAILS:
        detail = CATEGORY_DETAILS[selected_category]
        st.button(
            "← Back to all skin categories",
            on_click=lambda: st.session_state.pop("selected_category", None),
        )
        st.markdown(f"## {detail['icon']} {selected_category}")
        image_col, info_col = st.columns([1, 1.15], gap="large")
        with image_col:
            show_category_image(selected_category)
        with info_col:
            st.markdown("### What is it?")
            st.write(detail["what"])
            st.markdown("### Common symptoms")
            for item in detail["symptoms"]:
                st.markdown(f"- {item}")
        st.markdown("---")
        cause_col, care_col = st.columns(2, gap="large")
        with cause_col:
            st.markdown("### Possible causes and triggers")
            for item in detail["causes"]:
                st.markdown(f"- {item}")
        with care_col:
            st.markdown("### Basic care")
            for item in detail["care"]:
                st.markdown(f"- {item}")
        st.markdown("### Precautions")
        for item in detail["precautions"]:
            st.markdown(f"- {item}")
        st.info(
            "This information is for general awareness only. Similar-looking skin "
            "conditions can have different causes. A qualified dermatologist can "
            "provide an accurate assessment."
        )
    else:
        st.markdown("## Explore the skin categories")
        st.caption("Select a category to view its image and learn more about it.")

        cards = [
            ("Eczema", "Dry, itchy and irritated skin."),
            ("Psoriasis", "Raised, dry or scaly skin patches."),
            ("Ringworm", "A fungal infection that may form a ring-shaped rash."),
            ("Hives", "Raised, itchy welts that can appear suddenly."),
        ]

        columns = st.columns(2, gap="large")
        for i, (name, description) in enumerate(cards):
            with columns[i % 2]:
                with st.container(border=True):
                    show_category_image(name)
                    st.markdown(f"### {CATEGORY_DETAILS[name]['icon']} {name}")
                    st.write(description)
                    if st.button(
                        f"Learn more about {name}",
                        key=f"learn_{name}",
                        use_container_width=True,
                    ):
                        st.session_state["selected_category"] = name
                        st.rerun()

        st.markdown("")
        st.markdown("## Start an assessment")
        st.write(
            "Upload a clear skin image, select any symptoms you are experiencing, "
            "and review the model's experimental output."
        )
        if st.button("Go to Skin Assessment", use_container_width=False):
            st.session_state["page_nav"] = "Skin Assessment"
            st.rerun()

        st.markdown(
            '<div class="note">SkinSense AI is an educational prototype. '
            'It cannot confirm or rule out a skin condition.</div>',
            unsafe_allow_html=True,
        )


# =========================================================
# SKIN ASSESSMENT
# =========================================================
elif page == "Skin Assessment":
    st.markdown("## Skin Assessment")
    st.write(
        "Share a clear image and a little information about your symptoms "
        "to receive an experimental AI prediction."
    )

    left, right = st.columns([1.05, 0.95], gap="large")

    with left:
        st.markdown("### 01 · Upload an image")
        uploaded_file = st.file_uploader(
            "Choose a clear image of the affected skin area",
            type=["jpg", "jpeg", "png"],
            help="Use a well-lit, in-focus image. JPG, JPEG and PNG are supported.",
        )

        preview_image = None
        if uploaded_file is not None:
            try:
                preview_image = Image.open(uploaded_file).convert("RGB")
                st.image(
                    preview_image,
                    caption="Image preview",
                    use_container_width=True,
                )
            except (UnidentifiedImageError, OSError):
                st.error("This image could not be opened. Please upload another JPG or PNG image.")
                preview_image = None

    with right:
        st.markdown("### 02 · Symptoms")
        symptoms = st.multiselect(
            "Select any symptoms you are experiencing",
            [
                "Itching",
                "Redness",
                "Dry skin",
                "Rashes",
                "Swelling",
                "Burning sensation",
                "Scaling",
            ],
        )
        duration = st.selectbox(
            "How long have you experienced these symptoms?",
            [
                "Not sure",
                "Less than 1 week",
                "1–2 weeks",
                "2–4 weeks",
                "More than 1 month",
            ],
        )
        st.markdown(
            '<div class="note">Only upload an image you are comfortable sharing. '
            'Avoid including your face or other identifying details.</div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")
    analyze = st.button("Analyse image", type="primary", use_container_width=True)

    if analyze:
        if preview_image is None:
            st.warning("Please upload a valid skin image before continuing.")
        elif not symptoms:
            st.warning("Please select at least one symptom before continuing.")
        else:
            try:
                with st.spinner("Reviewing the image with the experimental model..."):
                    disease, confidence = predict_image(preview_image)
                    save_assessment(
                        db,
                        CURRENT_USER_EMAIL,
                        disease,
                        confidence,
                        symptoms,
                        duration,
                    )

                st.success("This assessment has been saved in your Patient History.")
                info = CARE_INFO.get(
                    disease,
                    {
                        "display": disease.replace("_", " ").title(),
                        "summary": "No additional information is available for this category.",
                        "care": [],
                        "precautions": [],
                    },
                )

                st.markdown("---")
                st.markdown('<div class="section-kicker">Assessment output</div>', unsafe_allow_html=True)
                st.markdown(
                    f"""
                    <div class="result-panel">
                        <div class="result-label">Possible model category</div>
                        <div class="result-name">{info["display"]}</div>
                        <div class="result-label">Model confidence score</div>
                        <h2 style="font-family:DM Sans,sans-serif !important; margin:.2rem 0;">
                            {confidence:.1f}%
                        </h2>
                        <p style="margin:.25rem 0 0 0;">
                            This score reflects the model's output, not the probability
                            that you have this condition.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.markdown("### Your submitted details")
                symptom_html = "".join(
                    f'<span class="pill">{s}</span>' for s in symptoms
                )
                st.markdown(
                    f'{symptom_html}<p><strong>Duration:</strong> {duration}</p>',
                    unsafe_allow_html=True,
                )

                st.markdown("### About this category")
                st.write(info["summary"])

                care_col, precaution_col = st.columns(2, gap="large")
                with care_col:
                    st.markdown("#### Basic skin-care awareness")
                    for item in info["care"]:
                        st.markdown(f"- {item}")
                with precaution_col:
                    st.markdown("#### Precautions")
                    for item in info["precautions"]:
                        st.markdown(f"- {item}")

                st.warning(
                    "Important: This is an experimental AI prediction, not a medical "
                    "diagnosis. The model may be incorrect and has limited validation "
                    "performance. Do not use this result to choose or delay treatment. "
                    "Consult a qualified dermatologist for an assessment."
                )
                st.info(
                    "If you have trouble breathing, or swelling of your lips, tongue "
                    "or throat, seek emergency medical care immediately."
                )

            except Exception as exc:
                st.error("The assessment could not be completed.")
                st.code(str(exc))


# =========================================================
# PATIENT HISTORY
# =========================================================
elif page == "Patient History":
    show_patient_history(db, CURRENT_USER_EMAIL)


# =========================================================
# ABOUT
# =========================================================
elif page == "About Project":
    st.markdown("## About SkinSense AI")
    st.markdown(
        """
        <section class="hero">
            <div class="eyebrow">Project overview</div>
            <div class="hero-title">Technology for skin awareness</div>
            <div class="hero-copy">
                SkinSense AI is an academic prototype that uses a
                Convolutional Neural Network (CNN) to analyse an uploaded
                skin image and return one of four trained categories.
                It also presents general skin-care awareness information.
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Project objectives")
    objectives = [
        "Explore image-based skin-condition classification using a CNN.",
        "Provide an easy-to-use interface for uploading a skin image.",
        "Display an experimental model output for four skin categories.",
        "Share general awareness information and encourage professional consultation.",
    ]
    for objective in objectives:
        st.markdown(f"- {objective}")

    st.markdown("### Technologies used")
    tech1, tech2, tech3 = st.columns(3)
    tech1.markdown("**Programming**  \nPython")
    tech2.markdown("**AI framework**  \nTensorFlow / CNN")
    tech3.markdown("**Web interface**  \nStreamlit")
    st.markdown(
        '<div class="note">This project is for educational and awareness purposes only. '
        'It is not a substitute for a dermatologist, medical examination or professional advice.</div>',
        unsafe_allow_html=True,
    )


# =========================================================
# FOOTER
# =========================================================
st.markdown(
    """
    <div class="footer">
        <strong>SkinSense AI</strong> · Skin Awareness Assistant<br>
        Academic project · Educational use only
    </div>
    """,
    unsafe_allow_html=True,
)
