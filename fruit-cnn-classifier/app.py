"""Meva CNN tasniflagichi uchun Streamlit web-ilova."""

from pathlib import Path

import streamlit as st
from PIL import Image, ImageOps

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "models" / "fruit_cnn.pth"
LABELS = {"apple": "Olma", "banana": "Banan", "orange": "Apelsin"}
COLORS = {"apple": "#d75b50", "banana": "#d7a928", "orange": "#ed824a"}

st.set_page_config(page_title="FruitVision — Meva AI", page_icon="🍊", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
.stApp {background:radial-gradient(ellipse at 8% 0%,#edf4e8 0,transparent 34%),#f8f9f6;color:#20291f;}
html,body,[class*="css"] {font-family:'DM Sans',sans-serif;}
.block-container {max-width:1160px;padding-top:1rem;padding-bottom:2.4rem;}
header[data-testid="stHeader"] {background:transparent;}
#MainMenu,footer {visibility:hidden;}
.topbar {display:flex;align-items:center;justify-content:space-between;padding:.5rem 0 1.5rem;border-bottom:1px solid #e6eae2;margin-bottom:1.5rem;}
.brand {display:flex;align-items:center;gap:.65rem;font-family:Manrope,sans-serif;font-weight:800;font-size:1.12rem;color:#283b2b;letter-spacing:-.03em;}
.brand-mark {display:grid;place-items:center;width:36px;height:36px;border-radius:12px;background:#315b3c;color:#fff;font-size:1.1rem;}
.top-right {font-size:.82rem;color:#768272;}
.top-status {padding:.42rem .72rem;background:#edf3e9;border:1px solid #e0e9d9;border-radius:99px;color:#527145;font-weight:600;}
.hero {position:relative;overflow:hidden;padding:2.6rem 2.7rem;border:1px solid #e4eadd;border-radius:26px;background:linear-gradient(115deg,#fff 6%,#f0f5eb 100%);box-shadow:0 14px 42px #253a1710;}
.hero:after {content:'🍎';position:absolute;right:7%;top:13%;font-size:clamp(4rem,9vw,7.3rem);opacity:.1;transform:rotate(14deg);}
.eyebrow {font-size:.72rem;font-weight:700;letter-spacing:.15em;text-transform:uppercase;color:#628052;}
.hero h1 {font-family:Manrope,sans-serif;font-size:clamp(2.15rem,5vw,3.55rem);line-height:1.08;letter-spacing:-.06em;margin:.8rem 0;color:#20291f;max-width:710px;}
.hero p {font-size:1.02rem;max-width:650px;color:#697465;margin:0;line-height:1.75;}
.pill {display:inline-block;margin-top:1.25rem;padding:.48rem .82rem;border-radius:99px;background:#e8f0e2;color:#4e7040;font-size:.82rem;font-weight:700;}
.section-heading {font-family:Manrope,sans-serif;font-size:1.16rem;font-weight:800;letter-spacing:-.03em;margin:0 0 .25rem;color:#263126;}
.panel {padding:1.4rem;border:1px solid #e7ebe3;border-radius:19px;background:#fff;box-shadow:0 8px 28px #283a1708;}
.muted {color:#758071;font-size:.9rem;line-height:1.65;}
.result {padding:1.55rem;border-radius:19px;background:linear-gradient(145deg,#fff,#fbfcf9);border:1px solid #e7ebe3;box-shadow:0 8px 28px #283a1708;}
.result-label {font-size:.72rem;letter-spacing:.13em;text-transform:uppercase;color:#7e8879;font-weight:700;}
.result-name {font-family:Manrope,sans-serif;font-size:2.25rem;font-weight:800;letter-spacing:-.05em;margin:.45rem 0;color:#263126;}
.stFileUploader [data-testid="stFileUploaderDropzone"] {border:1.5px dashed #cbd6c4;border-radius:16px;background:#fbfcfa;}
.stFileUploader [data-testid="stFileUploaderDropzone"]:hover {border-color:#678260;background:#f5f8f2;}
.stProgress > div > div > div > div {background:#537a4d;}
.stButton>button {border-radius:11px;border:0;background:#315b3c;color:white;font-weight:700;padding:.65rem 1rem;}
.footer {text-align:center;color:#879081;font-size:.8rem;padding:1.1rem 0 .2rem;}
@media(max-width:700px){.hero{padding:1.8rem 1.35rem}.hero:after{right:5%;top:5%;font-size:4rem}.block-container{padding-top:.5rem}.top-right{display:none}}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None, None, None, None
    import torch
    from torchvision import transforms
    from src.model import FruitCNN

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    classes = checkpoint.get("classes", ["apple", "banana", "orange"])
    model = FruitCNN(len(classes)).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    transform = transforms.Compose([
        transforms.Resize((checkpoint.get("image_size", 128),) * 2),
        transforms.ToTensor(),
        transforms.Normalize(checkpoint.get("mean", [0.485, 0.456, 0.406]),
                             checkpoint.get("std", [0.229, 0.224, 0.225])),
    ])
    return model, classes, transform, device


model, classes, preprocess, device = load_model()
status_text = "Model faol" if model is not None else "Modelni sozlash kerak"
st.markdown(f"""
<div class="topbar"><div class="brand"><span class="brand-mark">✳</span> fruitvision</div><div class="top-right"><span class="top-status">● &nbsp;{status_text}</span>&nbsp;&nbsp; CNN asosida</div></div>
<section class="hero">
 <div class="eyebrow">Sun’iy intellekt · Kompyuter ko‘rishi</div>
 <h1>Mevani bir qarashda taning.</h1>
 <p>Suratni yuklang, neyron tarmoq uni tahlil qilib, olma, banan yoki apelsin ekanini aniqlasin.</p>
 <span class="pill">3 ta meva sinfi &nbsp;·&nbsp; CNN texnologiyasi</span>
</section>
""", unsafe_allow_html=True)
st.write("")
left, right = st.columns([1.05, 0.95], gap="large")

with left:
    st.markdown('<div class="section-heading">Rasmni yuklang</div>', unsafe_allow_html=True)
    st.markdown('<p class="muted">Tahlil uchun meva suratini tanlang yoki bu maydonga olib keling.</p>', unsafe_allow_html=True)
    uploaded = st.file_uploader("JPG, JPEG yoki PNG formatini tanlang", type=["jpg", "jpeg", "png"],
                                label_visibility="collapsed")
    if uploaded:
        try:
            image = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
            st.image(image, use_container_width=True, caption="Tahlil qilinadigan rasm")
        except Exception as exc:
            st.error(f"Rasmni ochib bo‘lmadi: {exc}")
            image = None
    else:
        image = None
        st.markdown('<div class="panel"><div style="font-size:2.2rem;letter-spacing:.12em">🍎　🍌　🍊</div><br><b>Hali rasm tanlanmadi</b><p class="muted">JPG yoki PNG formatidagi aniq va yorug‘ suratdan foydalaning.</p></div>', unsafe_allow_html=True)

with right:
    st.markdown('<div class="section-heading">Tasniflash natijasi</div><p class="muted">Model taxmini va sinflar bo‘yicha ishonch darajasi</p>', unsafe_allow_html=True)
    if model is None:
        st.warning("Model hali o‘qitilmagan. Avval README dagi ko‘rsatma bo‘yicha dataset joylang va modelni o‘qiting.")
        st.code("python -m src.train --data data/raw", language="powershell")
    elif image is not None:
        import torch

        with torch.inference_mode():
            logits = model(preprocess(image).unsqueeze(0).to(device))
            probabilities = torch.softmax(logits, dim=1)[0].cpu().tolist()
        best = max(range(len(probabilities)), key=probabilities.__getitem__)
        slug = classes[best]
        name = LABELS.get(slug, slug.title())
        color = COLORS.get(slug, "#50815b")
        confidence = probabilities[best]
        st.markdown(f'<div class="result"><div class="result-label">Model bashorati</div><div class="result-name">{name}</div><div style="color:{color};font-size:1.05rem;font-weight:700">Ishonch: {confidence:.1%}</div><p class="muted">Model ushbu suratni eng katta ehtimol bilan <b>{name.lower()}</b> deb baholadi.</p></div>', unsafe_allow_html=True)
        st.write("")
        st.markdown("**Sinflar bo‘yicha ehtimollik**")
        for label, probability in sorted(zip(classes, probabilities), key=lambda item: item[1], reverse=True):
            st.progress(probability, text=f"{LABELS.get(label, label.title())} · {probability:.1%}")
        if confidence < 0.55:
            st.info("Ishonch darajasi past. Mevani yaqinroq va fonidan ajralib turadigan qilib suratga olib ko‘ring.")
    else:
        st.markdown('<div class="panel"><div style="font-size:1.6rem;color:#66805d">✦</div><b>Tahlilga tayyor</b><p class="muted">Rasm yuklangach, aniqlangan meva va ehtimollar shu yerda ko‘rinadi.</p></div>', unsafe_allow_html=True)

st.write("")
st.markdown("---")
st.markdown('<div class="section-heading" style="margin-bottom:1rem">Qanday ishlaydi?</div>', unsafe_allow_html=True)
f1, f2, f3 = st.columns(3)
for column, emoji, title, description in [
    (f1, "🧠", "CNN arxitekturasi", "Rasm xususiyatlarini qatlamma-qatlam o‘rganadi."),
    (f2, "✨", "Ma’lumot augmentatsiyasi", "O‘qitishda tasodifiy aylantirish va rang o‘zgarishi qo‘llanadi."),
    (f3, "📊", "Shaffof natija", "Uch sinf uchun model ishonch ehtimolini ko‘rsatadi."),
]:
    with column:
        st.markdown(f'<div class="panel"><div style="font-size:1.35rem">{emoji}</div><b>{title}</b><p class="muted">{description}</p></div>', unsafe_allow_html=True)

st.markdown('<div class="footer">FruitVision &nbsp;·&nbsp; CNN asosidagi meva tasniflagichi</div>', unsafe_allow_html=True)
