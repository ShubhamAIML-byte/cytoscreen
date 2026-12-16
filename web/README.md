# CytoScreen Web — in-browser SIPaKMeD classifier (Vercel)

Static site: the trained ResNet-50 runs in the visitor's browser with ONNX Runtime Web (WebAssembly).
No server, no uploads — images never leave the device.

- `public/model/backbone.onnx` — ResNet-50 up to layer4 (layers 1–3 fp16-stored/fp32 compute, layer 4 fp32; 73 MB)
- `public/model/head.bin` — 5×2048 linear head (+ bias), float32
- `public/core.js` — preprocessing (PIL-exact bilinear resize), TTA, MC dropout, closed-form Grad-CAM
- `public/app.js` — UI (tabs, Plotly charts, batch dashboard, model card)

Parity with the PyTorch model: resize ≤1 grey level vs PIL, class probabilities within 0.3 pp, identical top class.

Deploy: Vercel → Import `ShubhamAIML-byte/cytoscreen` → Root Directory `web` → Framework "Other" → Deploy.
Local: `python -m http.server -d public 8000` → http://localhost:8000
