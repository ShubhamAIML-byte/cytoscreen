"""CytoScreen - interactive Streamlit app for SIPaKMeD Pap-smear cell classification.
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
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image

from model_def import GradCAM, build_model, enable_dropout, target_layer

st.set_page_config(page_title="CytoScreen · Pap Smear Classifier", page_icon="🔬", layout="wide")

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "model")
CLASS_INFO = {
    "Superficial-Intermediate": ("Normal", "#2e7d32",
                                 "Mature squamous cells: large flat polygonal cytoplasm with a small, dense nucleus."),
    "Parabasal": ("Normal", "#43a047",
                  "Small, round immature squamous cells with a high nucleus-to-cytoplasm ratio."),
    "Metaplastic": ("Benign", "#f9a825",
                    "Cells from the transformation zone undergoing squamous metaplasia; rounded, with dense cytoplasm."),
    "Koilocytotic": ("Abnormal", "#ef6c00",
                     "Perinuclear halo with an enlarged, irregular nucleus — a classic cytopathic sign of HPV."),
    "Dyskeratotic": ("Abnormal", "#c62828",
                     "Prematurely keratinised cells, often in clusters, with dense orange cytoplasm."),
}
GROUP_ICON = {"Normal": "🟢", "Benign": "🟡", "Abnormal": "🔴"}
COLOR_MAP = {c: v[1] for c, v in CLASS_INFO.items()}
torch.set_num_threads(max(1, os.cpu_count() or 1))


# ================================================================ model loading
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


model, cfg, tf = load_model()


# ================================================================ inference (cached per image + settings)
def _entropy(p, axis=-1):
    return -(p * np.log(p + 1e-12)).sum(axis)


@st.cache_data(show_spinner=False, max_entries=256)
def analyze(img_bytes, mc_samples, tta):
    """Returns probs (K,), MC samples (T,K) or None, predictive entropy, mutual information."""
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    x = tf(img).unsqueeze(0)
    with torch.no_grad():
        model.eval()
        logits = model(x)
        if tta:
            logits = (logits + model(torch.flip(x, [3])) + model(torch.flip(x, [2]))) / 3
        probs = F.softmax(logits, 1)[0].numpy()
        samples = None
        if mc_samples > 1:
            enable_dropout(model)  # batched passes: each row gets its own dropout mask
            chunks = [F.softmax(model(x.repeat(n, 1, 1, 1)), 1)
                      for n in [5] * (mc_samples // 5) + ([mc_samples % 5] if mc_samples % 5 else [])]
            samples = torch.cat(chunks).numpy()  # small chunks keep memory low on 1 GB hosts
            model.eval()
    if samples is None:
        return probs, None, float(_entropy(probs)), None
    mean = samples.mean(0)
    ent = float(_entropy(mean))
    mi = float(ent - _entropy(samples).mean())
    return probs, samples, ent, max(mi, 0.0)


@st.cache_data(show_spinner=False, max_entries=256)
def gradcam(img_bytes, cls):
    layer = target_layer(model, cfg["model_name"])
    if layer is None:
        return None
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    cam_fn = GradCAM(model, layer)
    try:
        cam, _ = cam_fn(tf(img).unsqueeze(0), cls)
    finally:
        cam_fn.remove()
    return np.asarray(Image.fromarray(np.uint8(cam * 255)).resize(img.size, Image.BILINEAR), dtype=np.float32) / 255


def overlay(img, cam, alpha, cmap):
    heat = matplotlib.colormaps[cmap](cam)[..., :3]
    out = (1 - alpha) * np.asarray(img, dtype=np.float32) / 255 + alpha * heat
    return Image.fromarray(np.uint8(np.clip(out, 0, 1) * 255))


def model_view(img):
    """The 224x224 tensor the network actually receives, mapped back to RGB."""
    x = tf(img) * torch.tensor(cfg["std"]).view(3, 1, 1) + torch.tensor(cfg["mean"]).view(3, 1, 1)
    return Image.fromarray(np.uint8(x.clamp(0, 1).permute(1, 2, 0).numpy() * 255))


# ================================================================ charts
def prob_chart(probs, samples, highlight):
    classes = cfg["classes"]
    err = samples.std(0) if samples is not None else None
    colors = [COLOR_MAP.get(c, "#888") if c == highlight else "#b0bec5" for c in classes]
    fig = go.Figure(go.Bar(
        x=probs, y=classes, orientation="h", marker_color=colors,
        error_x=dict(type="data", array=err, visible=err is not None, color="#455a64"),
        text=[f"{p:.1%}" for p in probs], textposition="outside",
        hovertemplate="%{y}: %{x:.2%}<extra></extra>"))
    fig.update_layout(height=260, margin=dict(l=10, r=40, t=30, b=10), xaxis=dict(range=[0, 1.15], tickformat=".0%"),
                      title=dict(text="Class probabilities" + (" ± MC-dropout SD" if err is not None else ""),
                                 font=dict(size=14)), yaxis=dict(autorange="reversed"))
    return fig


def gauge(entropy, thr):
    h_max = float(np.log(len(cfg["classes"])))
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=entropy, number=dict(valueformat=".3f"),
        title=dict(text="Predictive entropy", font=dict(size=14)),
        gauge=dict(axis=dict(range=[0, h_max]), bar=dict(color="#37474f"),
                   steps=[dict(range=[0, thr], color="#c8e6c9"), dict(range=[thr, h_max], color="#ffcdd2")],
                   threshold=dict(line=dict(color="#c62828", width=3), value=thr))))
    fig.update_layout(height=230, margin=dict(l=20, r=20, t=50, b=10))
    return fig


def mc_chart(samples):
    df = pd.DataFrame(samples, columns=cfg["classes"]).melt(var_name="class", value_name="probability")
    fig = px.box(df, x="class", y="probability", color="class", points="all", color_discrete_map=COLOR_MAP)
    fig.update_layout(height=320, showlegend=False, margin=dict(l=10, r=10, t=30, b=10),
                      title=dict(text=f"Spread across {len(samples)} MC-dropout passes", font=dict(size=14)))
    return fig


# ================================================================ sidebar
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
    st.subheader("⚙️ Inference")
    mc_samples = st.slider("MC-dropout passes", 1, 50, 10,
                           help="Stochastic forward passes used to estimate uncertainty. 1 = off.")
    tta = st.toggle("Test-time augmentation (flips)", value=True)
    default_thr = float(cfg.get("entropy_threshold", 0.6)) if cfg else 0.6
    thr = st.slider("Referral threshold (entropy)", 0.0, round(float(np.log(5)), 2), round(default_thr, 2), 0.01,
                    help="Cells above this predictive entropy are flagged for a cytopathologist. "
                         "Default = 85th percentile on the validation set.")
    st.subheader("🎨 Grad-CAM")
    cam_alpha = st.slider("Heat-map opacity", 0.0, 1.0, 0.45, 0.05)
    cam_cmap = st.selectbox("Colour map", ["jet", "inferno", "viridis", "magma", "turbo"])
    st.divider()
    st.warning("Research prototype. Not a medical device — do not use for diagnosis.")

if model is None:
    st.header("Pap smear single-cell classification")
    st.error("No model found yet. Add `model.pt` and `config.json` (exported by the Kaggle notebook) "
             "to the `model/` folder, or set a `MODEL_URL` secret pointing to `model.pt`.")
    st.stop()


# ================================================================ views
def run_all(files):
    rows, data = [], {}
    for f in files:
        b = f.getvalue()
        probs, samples, ent, mi = analyze(b, mc_samples, tta)
        k = int(probs.argmax())
        label = cfg["classes"][k]
        data[f.name] = (b, probs, samples, ent, mi)
        rows.append({"file": f.name, "prediction": label, "group": CLASS_INFO.get(label, ("—",))[0],
                     "confidence": float(probs[k]), "entropy": ent, "epistemic_MI": mi, "refer": ent > thr,
                     **{c: float(p) for c, p in zip(cfg["classes"], probs)}})
    return pd.DataFrame(rows), data


def render_detail(name, b, probs, samples, ent, mi):
    img = Image.open(io.BytesIO(b)).convert("RGB")
    k = int(probs.argmax())
    label = cfg["classes"][k]
    group, _, desc = CLASS_INFO.get(label, ("—", "#888", ""))

    left, right = st.columns([1.15, 1], gap="large")
    with left:
        explain = st.selectbox("Explain which class?", cfg["classes"], index=k, key=f"exp_{name}",
                               help="Grad-CAM shows the regions that push the model towards this class.")
        cam = gradcam(b, cfg["classes"].index(explain))
        c1, c2 = st.columns(2)
        c1.image(img, caption=f"Input ({img.size[0]}×{img.size[1]})", width="stretch")
        if cam is not None:
            c2.image(overlay(img, cam, cam_alpha, cam_cmap), caption=f"Grad-CAM → {explain}",
                     width="stretch")
        else:
            c2.info("Grad-CAM is not available for pure transformer models.")
        if st.toggle("Show what the model sees (224 × 224, normalised)", key=f"mv_{name}"):
            st.image(model_view(img), width=224)

    with right:
        st.markdown(f"#### {GROUP_ICON.get(group, '⚪')} {label}")
        st.caption(f"**{group}** — {desc}")
        m1, m2, m3 = st.columns(3)
        m1.metric("Confidence", f"{probs[k]:.1%}")
        m2.metric("Entropy", f"{ent:.3f}", delta=f"{ent - thr:+.3f} vs thr", delta_color="inverse")
        m3.metric("Epistemic (MI)", "—" if mi is None else f"{mi:.4f}")
        if ent > thr:
            st.error("High uncertainty → refer to a cytopathologist.", icon="⚠️")
        else:
            st.success("Uncertainty within the accepted range.", icon="✅")
        st.plotly_chart(prob_chart(probs, samples, label), width="stretch", key=f"pc_{name}")

    g1, g2 = st.columns([1, 1.6])
    g1.plotly_chart(gauge(ent, thr), width="stretch", key=f"g_{name}")
    if samples is not None:
        g2.plotly_chart(mc_chart(samples), width="stretch", key=f"mc_{name}")
    else:
        g2.info("Set **MC-dropout passes** above 1 in the sidebar to see the uncertainty distribution.")


def render_batch(df, data):
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Cells analysed", len(df))
    k2.metric("Abnormal", f"{(df.group == 'Abnormal').mean():.0%}")
    k3.metric("Referred", f"{df.refer.mean():.0%}", help=f"Entropy > {thr:.2f}")
    k4.metric("Mean confidence", f"{df.confidence.mean():.1%}")

    c1, c2 = st.columns([1, 1.4])
    counts = df.prediction.value_counts().rename_axis("class").reset_index(name="cells")
    fig = px.pie(counts, names="class", values="cells", hole=0.45, color="class",
                 color_discrete_map=COLOR_MAP, title="Predicted classes")
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=50, b=10))
    c1.plotly_chart(fig, width="stretch", key="pie")
    plot_df = df.assign(status=np.where(df.refer, "referred", "accepted"))
    fig = px.scatter(plot_df, x="confidence", y="entropy", color="prediction", symbol="status", hover_name="file",
                     color_discrete_map=COLOR_MAP, title="Confidence vs uncertainty (dashed = referral threshold)")
    fig.add_hline(y=thr, line_dash="dash", line_color="#c62828")
    fig.update_traces(marker=dict(size=11, line=dict(width=1, color="white")))
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=50, b=10), xaxis_tickformat=".0%")
    c2.plotly_chart(fig, width="stretch", key="scatter")

    f1, f2 = st.columns([2, 1])
    keep = f1.multiselect("Filter classes", cfg["classes"], default=sorted(df.prediction.unique()))
    only_ref = f2.toggle("Only referred cells")
    view = df[df.prediction.isin(keep) & (df.refer | (not only_ref))]
    st.dataframe(
        view[["file", "prediction", "group", "confidence", "entropy", "epistemic_MI", "refer"]],
        hide_index=True, width="stretch",
        column_config={"confidence": st.column_config.ProgressColumn("confidence", format="%.2f",
                                                                      min_value=0, max_value=1),
                       "entropy": st.column_config.NumberColumn(format="%.3f"),
                       "epistemic_MI": st.column_config.NumberColumn("epistemic (MI)", format="%.4f"),
                       "refer": st.column_config.CheckboxColumn("refer?")})
    st.download_button("⬇️ Download CSV", df.to_csv(index=False), "cytoscreen_predictions.csv", "text/csv")

    if len(view):
        st.markdown("##### Thumbnails")
        cols = st.columns(6)
        for i, r in enumerate(view.itertuples()):
            flag = "⚠️ " if r.refer else ""
            cols[i % 6].image(Image.open(io.BytesIO(data[r.file][0])).convert("RGB"),
                              caption=f"{flag}{r.prediction} · {r.confidence:.0%}", width="stretch")


def render_model_card():
    st.markdown(f"### Model: `{cfg['model_name']}`")
    tm, ci = cfg.get("test_metrics", {}), cfg.get("test_95CI", {})
    if tm:
        names = {"acc": "Accuracy", "bal_acc": "Balanced accuracy", "f1": "Macro-F1", "kappa": "Cohen κ",
                 "mcc": "MCC", "auc": "Macro AUC (OvR)", "ece": "ECE (lower is better)"}
        st.dataframe(pd.DataFrame([{"metric": names.get(k, k), "test value": round(v, 4), "95% CI": ci.get(k, "")}
                                   for k, v in tm.items()]), hide_index=True, width="stretch")
        st.caption("Held-out test set split by source cluster image (no cell-level leakage); "
                   "95% CIs from a cluster bootstrap (B = 1000).")
    st.markdown("### Cell classes")
    for c in cfg["classes"]:
        g, _, d = CLASS_INFO.get(c, ("—", "", ""))
        st.markdown(f"- {GROUP_ICON.get(g, '⚪')} **{c}** ({g}) — {d}")
    st.markdown("### How the uncertainty is computed")
    st.markdown("With $T$ MC-dropout passes $p_t$ and their mean $\\bar p$:")
    st.latex(r"\mathbb{H}[\bar p] = -\sum_k \bar p_k \log \bar p_k \quad \text{(total: predictive entropy)}")
    st.latex(r"\mathrm{MI} = \mathbb{H}[\bar p] - \frac{1}{T}\sum_t \mathbb{H}[p_t] \quad \text{(epistemic: model uncertainty)}")
    st.markdown("A cell is **referred** when $\\mathbb{H}[\\bar p]$ exceeds the threshold set in the sidebar. "
                "Grad-CAM weights the last convolutional feature maps by the gradient of the chosen class score:")
    st.latex(r"L^c = \mathrm{ReLU}\Big(\sum_k \alpha_k^c A^k\Big),\qquad "
             r"\alpha_k^c = \frac{1}{Z}\sum_{i,j}\frac{\partial y^c}{\partial A^k_{ij}}")
    st.info("Research prototype trained on SIPaKMeD (4,049 single-cell crops). Not validated for clinical use.")


# ================================================================ page
st.header("Pap smear single-cell classification")
tab_an, tab_batch, tab_card = st.tabs(["🔬 Analyze", "📊 Batch dashboard", "🧠 Model card"])

with tab_an:
    files = st.file_uploader("Upload cropped single-cell images (BMP / PNG / JPG / TIFF)",
                             type=["bmp", "png", "jpg", "jpeg", "tif", "tiff"], accept_multiple_files=True)
    if not files:
        st.info("Upload one or more SIPaKMeD-style single-cell crops to start. "
                "Every control in the sidebar updates the results live.", icon="👆")
        df, data = pd.DataFrame(), {}
    else:
        with st.spinner(f"Analysing {len(files)} cell(s)…"):
            df, data = run_all(files)
        lookup = df.set_index("file")
        names = list(df.file)
        pick = names[0] if len(names) == 1 else st.selectbox(
            "Inspect cell", names,
            format_func=lambda n: f"{'⚠️ ' if lookup.loc[n, 'refer'] else ''}{n} → {lookup.loc[n, 'prediction']}")
        st.divider()
        render_detail(pick, *data[pick])

with tab_batch:
    if df.empty:
        st.info("Upload images in the **Analyze** tab to fill the dashboard.")
    else:
        render_batch(df, data)

with tab_card:
    render_model_card()
