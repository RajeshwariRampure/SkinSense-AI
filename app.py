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
