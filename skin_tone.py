import csv
import io
import os
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

st.set_page_config(
    page_title="AI Skin Tone & Fashion Color Recommendation System",
    page_icon="🎨",
    layout="wide",
)

APP_TITLE = "AI Skin Tone & Fashion Color Recommendation System"

try:
    BASE_DIR = Path(__file__).resolve().parent
except Exception:
    BASE_DIR = Path.cwd()

HISTORY_FILE = BASE_DIR / "history.csv"

BG_DARK = "#0f172a"
CARD    = "#1f2937"
CARD2   = "#243244"
TEXT    = "#f8fafc"
SUBTEXT = "#cbd5e1"
ACCENT  = "#3b82f6"
GREEN   = "#22c55e"
ORANGE  = "#f59e0b"
PURPLE  = "#8b5cf6"

# ── Thresholds ──────────────────────────────────────────────────────
BLUR_THRESHOLD     = 120.0   # Laplacian variance — below this = blocked
MIN_FACE_SIZE      = 60      # px — smallest face the detector accepts
MIN_FACE_NEIGHBORS = 6       # stricter than default to reduce false positives
# ────────────────────────────────────────────────────────────────────

TONE_PALETTES = {
    "Fair":     ["Navy Blue", "Royal Blue", "Emerald Green", "Deep Purple", "Black", "Maroon", "Red", "Dark Green"],
    "Medium":   ["Teal", "Olive Green", "Mustard Yellow", "Cobalt Blue", "Burgundy", "Coral", "Brown", "Navy Blue"],
    "Wheatish": ["Pastel Pink", "Sky Blue", "White", "Cream", "Bottle Green", "Purple", "Orange", "Chocolate Brown"],
    "Dark":     ["Yellow", "Sky Blue", "White", "Light Pink", "Orange", "Turquoise", "Gold", "Lime Green"],
}

SEASON_ADJUSTMENTS = {
    "Summer": {
        "boost":  ["Sky Blue", "Pastel Pink", "Mint Green", "Lavender", "White", "Coral", "Light Yellow"],
        "dampen": ["Black", "Dark Green", "Maroon", "Chocolate Brown"],
        "note":   "Light, cool, airy tones work best in summer heat.",
        "best":   ["Sky Blue", "Mint Green", "Lavender", "White", "Coral", "Pastel Pink", "Light Yellow", "Turquoise"],
    },
    "Winter": {
        "boost":  ["Navy Blue", "Black", "Deep Purple", "Maroon", "Charcoal Grey", "Dark Green", "Royal Blue"],
        "dampen": ["Pastel Pink", "Light Yellow", "Coral", "Lime Green"],
        "note":   "Deep, rich tones complement winter's cold and low light.",
        "best":   ["Navy Blue", "Deep Purple", "Maroon", "Black", "Charcoal Grey", "Dark Green", "Royal Blue", "Burgundy"],
    },
    "Spring": {
        "boost":  ["Coral", "Lime Green", "Mustard Yellow", "Orange", "Turquoise", "Pastel Pink", "Gold"],
        "dampen": ["Black", "Charcoal Grey", "Dark Brown", "Maroon"],
        "note":   "Fresh, warm, energetic colours match the spring mood.",
        "best":   ["Coral", "Lime Green", "Mustard Yellow", "Orange", "Turquoise", "Pastel Pink", "Gold", "Emerald Green"],
    },
    "Autumn": {
        "boost":  ["Brown", "Olive Green", "Mustard Yellow", "Burgundy", "Orange", "Dark Brown", "Gold"],
        "dampen": ["White", "Sky Blue", "Lime Green", "Pastel Pink"],
        "note":   "Earthy, warm, muted tones echo autumn foliage.",
        "best":   ["Brown", "Olive Green", "Mustard Yellow", "Burgundy", "Orange", "Dark Brown", "Gold", "Chocolate Brown"],
    },
}

GENDER_RECOMMENDATIONS = {
    "Male": {
        "Shirt":  ["Navy Blue", "White", "Teal", "Olive Green", "Sky Blue"],
        "Tie":    ["Maroon", "Black", "Grey", "Royal Blue", "Burgundy"],
        "Blazer": ["Black", "Navy Blue", "Charcoal Grey", "Dark Brown"],
        "Pants":  ["Black", "Grey", "Navy Blue", "Brown"],
        "Avoid":  ["Neon Pink", "Very Bright Purple", "Too Many Flashy Colors"],
    },
    "Female": {
        "Top/Dress":   ["Cream", "Sky Blue", "Pastel Pink", "Teal", "Maroon"],
        "Hijab/Scarf": ["Black", "Cream", "Olive Green", "Navy Blue", "Dusty Rose"],
        "Lipstick":    ["Nude", "Pink", "Deep Red", "Berry", "Rose"],
        "Accessories": ["Gold", "Silver", "Pearl White", "Rose Gold"],
        "Avoid":       ["Dull Mud Brown", "Washed-out Grey", "Clashing Neon Colors"],
    },
}

COLOR_HEX = {
    "Yellow":                "#FFD700",
    "Mint Green":            "#98ff98",
    "Lavender":              "#e6e6fa",
    "Light Yellow":          "#ffffe0",
    "Pink":                  "#ffc0cb",
    "Navy Blue":             "#1f3a93",
    "Royal Blue":            "#4169e1",
    "Emerald Green":         "#2ecc71",
    "Deep Purple":           "#6a0dad",
    "Black":                 "#111111",
    "Maroon":                "#800000",
    "Red":                   "#e74c3c",
    "Dark Green":            "#006400",
    "Teal":                  "#008080",
    "Olive Green":           "#808000",
    "Mustard Yellow":        "#e1ad01",
    "Cobalt Blue":           "#0047ab",
    "Burgundy":              "#800020",
    "Coral":                 "#ff7f50",
    "Brown":                 "#8b4513",
    "Pastel Pink":           "#f7c6d0",
    "Sky Blue":              "#87ceeb",
    "White":                 "#ffffff",
    "Cream":                 "#fffdd0",
    "Bottle Green":          "#006a4e",
    "Purple":                "#800080",
    "Orange":                "#ffa500",
    "Chocolate Brown":       "#d2691e",
    "Light Pink":            "#ffb6c1",
    "Turquoise":             "#40e0d0",
    "Gold":                  "#d4af37",
    "Lime Green":            "#32cd32",
    "Grey":                  "#808080",
    "Charcoal Grey":         "#36454f",
    "Dark Brown":            "#5c4033",
    "Dusty Rose":            "#d4a6a1",
    "Nude":                  "#e3c7a5",
    "Deep Red":              "#8b0000",
    "Berry":                 "#a52a6a",
    "Rose":                  "#ff66a3",
    "Silver":                "#c0c0c0",
    "Pearl White":           "#f8f8ff",
    "Rose Gold":             "#b76e79",
    "Very Bright Purple":    "#bf00ff",
    "Too Many Flashy Colors":"#ff00ff",
    "Neon Pink":             "#ff6ec7",
    "Dull Mud Brown":        "#836953",
    "Washed-out Grey":       "#b0b0b0",
    "Clashing Neon Colors":  "#39ff14",
}

TONE_LIGHTNESS_CENTERS = {
    "Fair":     78,
    "Medium":   65,
    "Wheatish": 53,
    "Dark":     40,
}

LIGHT_TEXT_COLORS = {
    "White", "Cream", "Pearl White", "Pastel Pink", "Sky Blue",
    "Light Pink", "Mint Green", "Lavender", "Light Yellow", "Pink",
}

# ══════════════════════════════════════════════════════════════════
# Validation helpers
# ══════════════════════════════════════════════════════════════════

def compute_blur_score(image_rgb: np.ndarray) -> float:
    """Laplacian variance — higher = sharper."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def detect_faces_strict(image_rgb: np.ndarray):
    """
    Returns list of face rectangles (x, y, w, h).
    Uses a tighter minNeighbors so random textures in scenery
    photos are very unlikely to trigger a false positive.
    """
    bgr  = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    face_cascade = load_face_cascade()
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.05,
        minNeighbors=MIN_FACE_NEIGHBORS,
        minSize=(MIN_FACE_SIZE, MIN_FACE_SIZE),
    )
    return faces if len(faces) > 0 else []


def validate_image(image_rgb: np.ndarray):
    """
    Gate-keeper — runs BEFORE any analysis.

    Returns (ok: bool, error_type: str | None, blur_score: float, faces)
      error_type is one of: "blurry" | "no_human" | None
    """
    blur_score = compute_blur_score(image_rgb)

    # Gate 1 — sharpness
    if blur_score < BLUR_THRESHOLD:
        return False, "blurry", blur_score, []

    # Gate 2 — must contain at least one human face
    faces = detect_faces_strict(image_rgb)
    if len(faces) == 0:
        return False, "no_human", blur_score, []

    return True, None, blur_score, faces


# ══════════════════════════════════════════════════════════════════
# Core utilities
# ══════════════════════════════════════════════════════════════════

def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def get_font(size=16):
    for p in ["arial.ttf", "C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/segoeui.ttf"]:
        try:
            return ImageFont.truetype(p, size=size)
        except Exception:
            pass
    return ImageFont.load_default()


@st.cache_resource
def load_face_cascade():
    return cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )


def palette_image(colors, width=900, height=260):
    if not colors:
        colors = ["White", "Black", "Grey"]
    cols   = max(1, 4 if len(colors) >= 4 else len(colors))
    rows   = int(np.ceil(len(colors) / cols))
    cell_w = width  // cols
    cell_h = height // rows
    img    = Image.new("RGB", (width, height), BG_DARK)
    draw   = ImageDraw.Draw(img)
    font   = get_font(16)

    for idx, name in enumerate(colors):
        row = idx // cols
        col = idx % cols
        x1  = col * cell_w;  y1 = row * cell_h
        x2  = x1 + cell_w;   y2 = y1 + cell_h
        fill = COLOR_HEX.get(name, "#999999")
        draw.rounded_rectangle(
            [x1+10, y1+10, x2-10, y2-10], radius=20,
            fill=fill, outline="#ffffff", width=2,
        )
        text_color = "#111111" if name in LIGHT_TEXT_COLORS else "#ffffff"
        bbox   = draw.textbbox((0, 0), name, font=font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
        tx = x1 + (cell_w - text_w) / 2
        ty = y2 - text_h - 18
        draw.text((tx+1, ty+1), name, fill="#000000",  font=font)
        draw.text((tx,   ty),   name, fill=text_color, font=font)
    return img


def detect_face_and_crop(image_rgb, predetected_faces):
    """
    Uses faces already found by validate_image — no second detection pass.
    """
    annotated = image_rgb.copy()
    faces     = predetected_faces

    if len(faces) > 0:
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        x1 = clamp(x + int(0.06*w), 0, image_rgb.shape[1]-1)
        y1 = clamp(y + int(0.10*h), 0, image_rgb.shape[0]-1)
        x2 = clamp(x + int(0.94*w), 0, image_rgb.shape[1])
        y2 = clamp(y + int(0.90*h), 0, image_rgb.shape[0])
        face_crop = image_rgb[y1:y2, x1:x2].copy()
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 80, 80), 3)
        cv2.putText(annotated, "Face", (x1, max(25, y1-10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 80, 80), 2)
        return annotated, face_crop, (x1, y1, x2, y2)

    # Should never reach here after validation, but safe fallback
    h, w, _ = image_rgb.shape
    x1, x2  = int(w*0.30), int(w*0.70)
    y1, y2  = int(h*0.22), int(h*0.75)
    face_crop = image_rgb[y1:y2, x1:x2].copy()
    return annotated, face_crop, (x1, y1, x2, y2)


def classify_skin_tone(face_rgb):
    if face_rgb is None or face_rgb.size == 0:
        return None, None, None
    h, w  = face_rgb.shape[:2]
    inner = face_rgb[int(h*0.10):int(h*0.90), int(w*0.10):int(w*0.90)]
    if inner.size == 0:
        inner = face_rgb

    # CLAHE lighting correction
    lab_raw = cv2.cvtColor(inner, cv2.COLOR_RGB2LAB)
    clahe   = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    l, a, b = cv2.split(lab_raw)
    l_eq    = clahe.apply(l)
    inner   = cv2.cvtColor(cv2.merge([l_eq, a, b]), cv2.COLOR_LAB2RGB)

    ycrcb = cv2.cvtColor(inner, cv2.COLOR_RGB2YCrCb)
    hsv   = cv2.cvtColor(inner, cv2.COLOR_RGB2HSV)
    lab   = cv2.cvtColor(inner, cv2.COLOR_RGB2LAB)

    mask_ycrcb = cv2.inRange(ycrcb,
        np.array([0,   130, 75],  dtype=np.uint8),
        np.array([255, 180, 135], dtype=np.uint8))
    mask_hsv = cv2.inRange(hsv,
        np.array([0,  10, 40],   dtype=np.uint8),
        np.array([50, 255, 255],  dtype=np.uint8))
    mask = cv2.bitwise_and(mask_ycrcb, mask_hsv)

    l_channel = lab[:, :, 0]
    l_values  = l_channel[mask > 0]
    if len(l_values) < 80:
        l_values = l_channel.reshape(-1)

    raw_l     = float(np.percentile(l_values, 70))
    lightness = raw_l * 100.0 / 255.0
    tone      = min(TONE_LIGHTNESS_CENTERS,
                    key=lambda t: abs(lightness - TONE_LIGHTNESS_CENTERS[t]))
    distance  = abs(lightness - TONE_LIGHTNESS_CENTERS[tone])
    confidence = clamp(100 - distance * 3.0, 55, 99)
    return tone, float(confidence), lightness


def recommend_for_tone_and_style(tone, style_mode):
    base = TONE_PALETTES.get(tone, ["White", "Black", "Grey"])
    if style_mode == "Male":
        return {
            "Shirt":  base[:5],
            "Tie":    GENDER_RECOMMENDATIONS["Male"]["Tie"],
            "Blazer": GENDER_RECOMMENDATIONS["Male"]["Blazer"],
            "Pants":  GENDER_RECOMMENDATIONS["Male"]["Pants"],
            "Avoid":  GENDER_RECOMMENDATIONS["Male"]["Avoid"],
        }
    if style_mode == "Female":
        return {
            "Top/Dress":   base[:5],
            "Hijab/Scarf": GENDER_RECOMMENDATIONS["Female"]["Hijab/Scarf"],
            "Lipstick":    GENDER_RECOMMENDATIONS["Female"]["Lipstick"],
            "Accessories": GENDER_RECOMMENDATIONS["Female"]["Accessories"],
            "Avoid":       GENDER_RECOMMENDATIONS["Female"]["Avoid"],
        }
    return {
        "Clothing Colors": base[:6],
        "Avoid": ["Very dull colors", "Clashing neon colors"],
    }


def flatten_recommendation_colors(recommendations):
    ordered, seen = [], set()
    for cat, items in recommendations.items():
        if cat == "Avoid":
            continue
        for item in items:
            if item not in seen:
                seen.add(item)
                ordered.append(item)
    return ordered[:8] if ordered else ["White", "Black", "Grey"]


def apply_season_filter(colors, season):
    if season == "None":
        return colors
    adj    = SEASON_ADJUSTMENTS.get(season, {})
    boost  = set(adj.get("boost",  []))
    dampen = set(adj.get("dampen", []))
    front, middle, back = [], [], []
    for c in colors:
        if c in boost:       front.append(c)
        elif c in dampen:    back.append(c)
        else:                middle.append(c)
    return front + middle + back


def save_history(image_name, tone, tone_conf, style_mode,
                 style_conf, lightness, recommendations):
    row = {
        "timestamp":        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "image_name":       image_name,
        "skin_tone":        tone,
        "tone_confidence":  f"{tone_conf:.2f}",
        "style_mode":       style_mode,
        "style_confidence": f"{style_conf:.2f}",
        "lightness":        f"{lightness:.2f}",
        "recommendations":  " | ".join(
            f"{k}: {', '.join(v)}" for k, v in recommendations.items()
        ),
    }
    file_exists = HISTORY_FILE.exists()
    with open(HISTORY_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def build_report_text(image_name, tone, tone_conf, style_mode,
                      style_conf, lightness, recommendations, season_mode):
    lines = [
        "AI Skin Tone & Fashion Color Recommendation Report",
        "=" * 55,
        f"Image          : {image_name}",
        f"Detected Tone  : {tone}",
        f"Tone Confidence: {tone_conf:.2f}%",
        f"Style Mode     : {style_mode}",
        f"Style Confidence:{style_conf:.2f}%",
        f"Lab Lightness  : {lightness:.2f}",
        f"Season         : {season_mode}",
        "",
        "Recommendations:",
    ]
    for category, items in recommendations.items():
        lines.append(f"  - {category}: {', '.join(items)}")
    if season_mode != "None":
        best = SEASON_ADJUSTMENTS[season_mode]["best"]
        lines.append("")
        lines.append(f"Best colours for {season_mode}:")
        lines.append(f"  {', '.join(best)}")
    lines.append("")
    lines.append("Note: Skin tone detection is heuristic-based and may vary with lighting.")
    lines.append("Note: Style mode is selected by the user to keep suggestions accurate.")
    return "\n".join(lines)


def style_css():
    return f"""
    <style>
        .stApp {{
            background: linear-gradient(180deg, {BG_DARK} 0%, #0b1220 100%);
            color: {TEXT};
        }}
        div[data-testid="stMetric"] {{
            background-color: {CARD};
            border: 1px solid #334155;
            padding: 12px;
            border-radius: 14px;
        }}
        section[data-testid="stSidebar"] {{
            background-color: #0b1220;
        }}
    </style>
    """


def load_history_df():
    if HISTORY_FILE.exists():
        try:
            return pd.read_csv(HISTORY_FILE)
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()


def pil_to_bytes(img: Image.Image, fmt="PNG"):
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


# ══════════════════════════════════════════════════════════════════
# UI
# ══════════════════════════════════════════════════════════════════

st.markdown(style_css(), unsafe_allow_html=True)
st.title(APP_TITLE)
st.caption("Upload a clear face photo to detect skin tone and get personalised colour recommendations.")

with st.sidebar:
    st.header("Settings")
    style_mode   = st.radio("Style Mode", ["Male", "Female", "Auto"], index=0)
    show_history = st.checkbox("Show saved history", value=False)
    season_mode  = st.selectbox(
        "Season", ["None", "Spring", "Summer", "Autumn", "Winter"], index=0
    )
    st.write("Auto mode gives neutral color suggestions.")
    st.write("Male/Female mode gives category-specific suggestions.")

uploaded = st.file_uploader(
    "Upload an image", type=["jpg", "jpeg", "png", "bmp", "webp"]
)

col_top1, col_top2 = st.columns([1.05, 1])

if uploaded is None:
    with col_top1:
        st.info("Upload a face image to start.")
    with col_top2:
        st.info("Results will appear here.")
    if show_history:
        hist_df = load_history_df()
        st.subheader("Saved History")
        if hist_df.empty:
            st.warning("No history saved yet.")
        else:
            st.dataframe(hist_df, use_container_width=True)
    st.stop()

# ── Load image ───────────────────────────────────────────────────
try:
    image = Image.open(uploaded).convert("RGB")
except Exception as e:
    st.error(f"Could not open image: {e}")
    st.stop()

image_np   = np.array(image)
image_name = getattr(uploaded, "name", "uploaded_image")

# ══════════════════════════════════════════════════════════════════
# GATE — validate before doing anything else
# ══════════════════════════════════════════════════════════════════
ok, error_type, blur_score, detected_faces = validate_image(image_np)

if not ok:
    # Always show the uploaded image so the user can see what they uploaded
    with col_top1:
        st.subheader("Uploaded Image")
        st.image(image_np, use_container_width=True)

    with col_top2:
        if error_type == "blurry":
            st.error("🚫 Image is too blurry — no results will be shown.")
            st.markdown(
                f"""
                **Sharpness score:** `{blur_score:.1f}` (minimum required: `{BLUR_THRESHOLD}`)

                **Why this matters:** A blurry image means skin pixel colours
                cannot be read accurately, so any tone result would be unreliable.

                **What to do:**
                - Take the photo in good natural light
                - Hold the camera still — avoid motion blur
                - Make sure the face is in focus and fills a good portion of the frame
                - Avoid heavy filters or compression
                """
            )
        elif error_type == "no_human":
            st.error("🚫 No human face detected — no results will be shown.")
            st.markdown(
                f"""
                **Sharpness score:** `{blur_score:.1f}` ✓ (image is sharp enough)

                **What went wrong:** This app analyses human skin tone from a face photo.
                The uploaded image does not appear to contain a human face —
                it may be a landscape, object, animal, or heavily obscured face.

                **What to do:**
                - Upload a photo where a human face is clearly visible
                - The face should be front-facing and well-lit
                - Avoid sunglasses, masks, or heavy obstructions covering the face
                - Make sure the face is large enough in the frame
                """
            )
    st.stop()   # ← hard stop — nothing below runs

# ══════════════════════════════════════════════════════════════════
# Image passed validation — run full analysis
# ══════════════════════════════════════════════════════════════════
annotated_np, face_crop_np, bbox = detect_face_and_crop(image_np, detected_faces)
tone, tone_conf, lightness       = classify_skin_tone(face_crop_np)

if tone is None:
    st.error("Could not extract skin tone from the detected face. Please try a different photo.")
    st.stop()

if style_mode == "Auto":
    style_conf = 0.0
    recommendations = {
        "Clothing Colors": TONE_PALETTES.get(tone, ["White", "Black", "Grey"])[:6],
        "Avoid": ["Very dull colors", "Clashing neon colors"],
    }
else:
    style_conf = 100.0
    recommendations = recommend_for_tone_and_style(tone, style_mode)

palette_colors     = flatten_recommendation_colors(recommendations)
palette_colors     = apply_season_filter(palette_colors, season_mode)
palette_img        = palette_image(palette_colors)
season_palette_img = None
if season_mode != "None":
    season_palette_img = palette_image(
        SEASON_ADJUSTMENTS[season_mode]["best"], width=900, height=130
    )

save_history(image_name, tone, tone_conf, style_mode,
             style_conf, lightness, recommendations)
report_text = build_report_text(
    image_name, tone, tone_conf, style_mode,
    style_conf, lightness, recommendations, season_mode,
)

# ── Left column — image ──────────────────────────────────────────
with col_top1:
    st.subheader("Uploaded Image + Face Box")
    st.image(annotated_np, use_container_width=True)
    if blur_score < 200:
        st.warning(f"Sharpness score: {blur_score:.1f} — acceptable but not ideal")
    else:
        st.success(f"Sharpness score: {blur_score:.1f} — sharp image ✓")

# ── Right column — results ───────────────────────────────────────
with col_top2:
    st.subheader("Detection Result")
    m1, m2, m3 = st.columns(3)
    m1.metric("Style Mode",      style_mode)
    m2.metric("Skin Tone",       tone)
    m3.metric("Tone Confidence", f"{tone_conf:.2f}%")
    st.metric("Lightness",        f"{lightness:.2f}")
    st.metric("Style Confidence", f"{style_conf:.2f}%")

    st.markdown("### Recommended Colors by Category")
    if season_mode != "None":
        note = SEASON_ADJUSTMENTS[season_mode]["note"]
        st.caption(f"Season ({season_mode}): {note}")

    for category, items in recommendations.items():
        st.markdown(f"**{category}**")
        for item in items:
            st.markdown(f"- {item}")

    st.markdown("### Your Colour Palette")
    st.caption("Season-boosted colours appear first.")
    st.image(palette_img, use_container_width=True)

# ── Season best colours (full width) ────────────────────────────
if season_mode != "None" and season_palette_img is not None:
    st.markdown(f"### Best Colours for {season_mode}")
    st.caption(
        f"{SEASON_ADJUSTMENTS[season_mode]['note']} "
        "These are universally recommended colours for this season, regardless of skin tone."
    )
    pill_html = " ".join(
        f'<span style="display:inline-block;margin:3px 4px;padding:4px 12px;'
        f'border-radius:20px;background:{COLOR_HEX.get(c,"#999")};'
        f'color:{"#111" if c in LIGHT_TEXT_COLORS else "#fff"};'
        f'font-size:13px;font-weight:500;">{c}</span>'
        for c in SEASON_ADJUSTMENTS[season_mode]["best"]
    )
    st.markdown(pill_html, unsafe_allow_html=True)
    st.image(season_palette_img, use_container_width=True)

# ── Report ───────────────────────────────────────────────────────
st.markdown("### Simple Report")
st.text_area("Report", report_text, height=280)
st.download_button(
    "Download Report as Text",
    data=report_text.encode("utf-8"),
    file_name="skin_tone_report.txt",
    mime="text/plain",
)

if show_history:
    st.markdown("### Saved History")
    hist_df = load_history_df()
    if hist_df.empty:
        st.warning("No history saved yet.")
    else:
        st.dataframe(hist_df, use_container_width=True)

with st.expander("How it works"):
    st.write(
        """
        1. **Blur gate** — Laplacian variance is measured. If below the threshold the
           image is rejected immediately with no results shown.
        2. **Face gate** — OpenCV Haar cascade runs with stricter settings (higher
           minNeighbors). If no human face is found, the image is rejected with a
           clear explanation and no results are shown.
        3. Only after both gates pass does the app proceed to CLAHE correction,
           skin-pixel masking, Lab lightness percentile, and colour recommendation.
        4. Season filter re-orders the palette so seasonally boosted colours appear first,
           and a dedicated season palette is shown separately.
        """
    )
    st.write("This is a rule-based academic project. Extreme lighting can still affect results.")