# CytoScreen — SIPaKMeD cervical cell classification: Kaggle → Streamlit

```
cytoscreen/
├── cervical_cancer_sipakmed_pipeline.ipynb   # train + evaluate + export (run on Kaggle)
├── app.py               # Streamlit UI: upload → prediction, uncertainty, Grad-CAM, CSV
├── model_def.py         # CytoFusionNet + Grad-CAM (same file the notebook writes)
├── requirements.txt     # CPU-only PyTorch (small, fast build)
├── Dockerfile           # optional: Render / Railway / HF Spaces (Docker)
└── model/               # ← model.pt + config.json go here
```

## 1 — Train on Kaggle
1. Kaggle → **New Notebook** → *File → Import Notebook* → GitHub → `ShubhamAIML-byte/cytoscreen` → `cervical_cancer_sipakmed_pipeline.ipynb`.
2. **Add Input** → search `SIPaKMeD` → add a copy containing `im_<Class>/.../CROPPED/*.bmp`.
3. Settings: **Accelerator = GPU T4 ×2 or P100**, **Internet = On** (Kaggle needs a phone-verified account for both).
4. **Save Version → Save & Run All (Commit)**. All 6 models take roughly 1.5–3 h on a T4.
   For a quick run: `CFG["models"] = ["efficientnet_b0", "cytofusion"]`, `CFG["epochs"] = 15`.
5. From the version's **Output**, download `streamlit_app/model/model.pt` and `config.json` (plus `results.csv` and `figures/`).

## 2 — Add the model and go live
Open `model/` in this repo → **Add file → Upload files** → drop `model.pt` + `config.json` → Commit.
Streamlit Cloud redeploys automatically.

If `model.pt` is over 100 MB, host it (GitHub Release / Hugging Face Hub) and add the secret in the
Streamlit app's **Settings → Secrets**:
```toml
MODEL_URL = "https://huggingface.co/<user>/cytoscreen/resolve/main/model.pt"
```

## Run locally
```bash
git clone https://github.com/ShubhamAIML-byte/cytoscreen && cd cytoscreen
pip install -r requirements.txt
streamlit run app.py
```
Docker: `docker build -t cytoscreen . && docker run -p 8501:8501 cytoscreen`

## What the app shows
- Predicted class + clinical group (Normal / Benign / Abnormal), TTA-averaged probabilities
- MC-dropout **predictive entropy** and **mutual information**; cells above the validation-derived
  entropy threshold are flagged **"refer to cytopathologist"**
- **Grad-CAM** heat-map (CNN models and CytoFusionNet)
- Batch upload with CSV export, and the model's held-out test metrics in the sidebar

> Research prototype only — not a medical device.
