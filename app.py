"""CytoScreen - Streamlit app for SIPaKMeD Pap-smear cell classification.
Run locally:  streamlit run app.py
"""
import glob
import io
import json
import os
import tempfile

import matplotlib
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image

from model_def import GradCAM, build_model, enable_dropout, target_layer

st.set_page_config(page_title="CytoScreen · Pap Smear Classifier", page_icon="🔬", layout="wide")

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "model")
CATEGORY = {
    "Superficial-Intermediate": ("Normal", "🟢"),
    "Parabasal": ("Normal", "🟢"),
    "Metaplastic": ("Benign", "🟡"),
    "Koilocytotic": ("Abnormal", "🔴"),
    "Dyskeratotic": ("Abnormal", "🔴"),
}
torch.set_num_threads(max(1, os.cpu_count() or 1))


# ---------------------------------------------------------------- model loading
def _secret(key):
    try:
        return st.secrets.get(key)
    except Exception:  # no secrets.toml
        return os.environ.get(key)


@st.cache_resource(show_spinner="Loading model…")
def load_model():
    cfg_path = os.path.join(MODEL_DIR, "config.json")
    w_path = os.path.join(MODEL_DIR, "model.pt")
    if not os.path.exists(cfg_path):
        return None, None, None
    cfg = json.load(open(cfg_path))
    parts = sorted(glob.glob(os.path.join(MODEL_DIR, "model.pt.part*")))
    if not os.path.exists(w_path) and parts:  # GitHub web upload caps files at 25 MB -> rejoin parts
        w_path = os.path.join(tempfile.gettempdir(), "cytoscreen_model.pt")
        with open(w_path, "wb") as out:
            for part in parts:
                with open(part, "rb") as fh:
                    out.write(fh.read())
    if not os.path.exists(w_path):  # weights too big for GitHub -> download once
        url = _secret("MODEL_URL")
        if not url:
            return None, cfg, None
        torch.hub.download_url_to_file(url, w_path, progress=False)
    model = build_model(cfg["model_name"], len(cfg["classes"]), pretrained=False)
    sd = torch.load(w_path, map_location="cpu")
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()})
    model.eval()
    s = cfg["img_size"]
    tf = T.Compose([T.Resize((s, s)), T.ToTensor(), T.Normalize(cfg["mean"], cfg["std"])])
    return model, cfg, tf


# ---------------------------------------------------------------- inference
@torch.no_grad()
def predict(model, x, mc_samples):
    model.eval()
    logits = (model(x) + model(torch.flip(x, [3])) + model(torch.flip(x, [2]))) / 3  # TTA
    probs = F.softmax(logits, 1)[0].numpy()
    if mc_samples <= 1:
        return probs, None, None
    enable_dropout(model)
    mc = torch.stack([F.softmax(model(x), 1)[0] for _ in range(mc_samples)]).numpy()
    model.eval()
    mean = mc.mean(0)
    entropy = float(-(mean * np.log(mean + 1e-12)).sum())                     # total uncertainty
    aleatoric = float(-(mc * np.log(mc + 1e-12)).sum(1).mean())
    return probs, entropy, entropy - aleatoric                                  # MI = epistemic


def gradcam_overlay(model, name, x, img, cls):
    layer = target_layer(model, name)
    if layer is None:
        return None
    cam_fn = GradCAM(model, layer)
    try:
        cam, _ = cam_fn(x, cls)
    finally:
        cam_fn.remove()
    cam = Image.fromarray(np.uint8(cam * 255)).resize(img.size, Image.BILINEAR)
    heat = matplotlib.colormaps["jet"](np.asarray(cam) / 255.0)[..., :3]
    out = 0.55 * np.asarray(img, dtype=np.float32) / 255 + 0.45 * heat
    return Image.fromarray(np.uint8(np.clip(out, 0, 1) * 255))


# ---------------------------------------------------------------- UI
model, cfg, tf = load_model()

with st.sidebar:
    st.title("🔬 CytoScreen")
    st.caption("SIPaKMeD 5-class cervical cell classifier")
    if cfg:
        st.markdown(f"**Model:** `{cfg['model_name']}`")
        tm = cfg.get("test_metrics", {})
        if tm:
            c1, c2 = st.columns(2)
            c1.metric("Test accuracy", f"{tm.get('acc', 0):.3f}")
            c2.metric("Macro-F1", f"{tm.get('f1', 0):.3f}")
            c1.metric("Cohen κ", f"{tm.get('kappa', 0):.3f}")
            c2.metric("AUC", f"{tm.get('auc', 0):.3f}")
    st.divider()
    mc_samples = st.slider("MC-dropout passes (uncertainty)", 1, 30, 10,
                           help="More passes = better uncertainty estimate, slower on CPU.")
    show_cam = st.toggle("Show Grad-CAM", value=True)
    thr = cfg.get("entropy_threshold", 0.6) if cfg else 0.6
    st.divider()
    st.warning("Research prototype. Not a medical device — do not use for diagnosis.")

st.header("Pap smear single-cell classification")

if model is None:
    st.error("No model found yet. Add `model.pt` and `config.json` (exported by the Kaggle notebook) "
             "to the `model/` folder, or set a `MODEL_URL` secret pointing to `model.pt`.")
    st.stop()

files = st.file_uploader("Upload cropped cell images (BMP / PNG / JPG / TIFF)",
                         type=["bmp", "png", "jpg", "jpeg", "tif", "tiff"], accept_multiple_files=True)

rows = []
for f in files or []:
    img = Image.open(io.BytesIO(f.read())).convert("RGB")
    x = tf(img).unsqueeze(0)
    probs, ent, mi = predict(model, x, mc_samples)
    k = int(probs.argmax())
    label = cfg["classes"][k]
    cat, dot = CATEGORY.get(label, ("—", "⚪"))
    refer = ent is not None and ent > thr

    with st.container(border=True):
        st.subheader(f.name)
        cols = st.columns([1, 1, 1.4]) if show_cam else st.columns([1, 1.6])
        cols[0].image(img, caption="Input", use_container_width=True)
        if show_cam:
            ov = gradcam_overlay(model, cfg["model_name"], x, img, k)
            if ov is not None:
                cols[1].image(ov, caption="Grad-CAM", use_container_width=True)
            else:
                cols[1].info("Grad-CAM not available for pure transformer models.")
        res = cols[-1]
        res.markdown(f"### {dot} {label}")
        res.markdown(f"**Category:** {cat} &nbsp;·&nbsp; **Confidence:** {probs[k]:.1%}")
        if ent is not None:
            res.markdown(f"**Predictive entropy:** {ent:.3f} &nbsp;·&nbsp; **Epistemic (MI):** {mi:.3f}")
            if refer:
                res.error("High uncertainty → refer to a cytopathologist.")
            else:
                res.success("Uncertainty within accepted range.")
        res.bar_chart(pd.DataFrame({"probability": probs}, index=cfg["classes"]), horizontal=True)

    rows.append({"file": f.name, "prediction": label, "category": cat, "confidence": round(float(probs[k]), 4),
                 "entropy": None if ent is None else round(ent, 4), "refer": refer,
                 **{c: round(float(p), 4) for c, p in zip(cfg["classes"], probs)}})

if rows:
    st.divider()
    df = pd.DataFrame(rows)
    st.subheader("Batch summary")
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.download_button("Download CSV", df.to_csv(index=False), "cytoscreen_predictions.csv", "text/csv")
