"""Shared model code: used by the Kaggle training notebook AND the Streamlit app.
Keep one copy so the saved weights always match the architecture."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class CytoFusionNet(nn.Module):
    """Hybrid CNN-ViT for Pap-smear cell classification.

    EfficientNet-B0 gives local texture/chromatin tokens (7x7 = 49 tokens);
    ViT-S/16 gives global shape context (197 tokens). CNN tokens query the ViT
    tokens through cross-attention, then a learned gate fuses the pooled CNN
    stream with the ViT [CLS] token:
        z = g * c + (1 - g) * v_cls,   g = sigmoid(W [c ; v_cls])
    """

    def __init__(self, n_classes=5, pretrained=True, dim=384, heads=6, drop=0.3):
        super().__init__()
        self.cnn = timm.create_model("efficientnet_b0", pretrained=pretrained, num_classes=0)
        self.vit = timm.create_model("vit_small_patch16_224", pretrained=pretrained, num_classes=0)
        self.cnn_proj = nn.Conv2d(self.cnn.num_features, dim, kernel_size=1)
        self.cross = nn.MultiheadAttention(dim, heads, dropout=0.1, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.gate = nn.Sequential(nn.Linear(2 * dim, dim), nn.Sigmoid())
        self.drop = nn.Dropout(drop)
        self.head = nn.Linear(dim, n_classes)

    def forward(self, x):
        c = self.cnn_proj(self.cnn.forward_features(x))       # B, dim, 7, 7
        c = c.flatten(2).transpose(1, 2)                       # B, 49, dim
        v = self.vit.forward_features(x)                       # B, 197, dim
        f, _ = self.cross(c, v, v)                             # CNN queries ViT
        c = self.norm(c + f).mean(1)                           # B, dim
        v_cls = v[:, 0]
        g = self.gate(torch.cat([c, v_cls], dim=1))
        z = g * c + (1 - g) * v_cls
        return self.head(self.drop(z))


def build_model(name, n_classes=5, pretrained=True):
    if name == "cytofusion":
        return CytoFusionNet(n_classes, pretrained=pretrained)
    return timm.create_model(name, pretrained=pretrained, num_classes=n_classes, drop_rate=0.3)


def enable_dropout(model):
    """Turn dropout back on at inference time for Monte-Carlo dropout.

    timm CNNs such as ResNet and EfficientNet apply their head dropout functionally
    (F.dropout, no nn.Dropout module), so for them a pre-hook on the classifier
    applies dropout while the classifier is in train mode and the model is in eval
    mode. model.eval() switches it off again; training is unaffected.
    """
    has_module = False
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()
            has_module = True
    p = getattr(model, "drop_rate", 0.0)
    if not has_module and p and hasattr(model, "get_classifier"):
        clf = model.get_classifier()
        if not hasattr(clf, "_mc_hook"):
            clf._mc_hook = clf.register_forward_pre_hook(
                lambda mod, inp: (F.dropout(inp[0], p=p, training=mod.training and not model.training),) + tuple(inp[1:]))
        clf.train()


def target_layer(model, name):
    """Layer used for Grad-CAM (None = not supported, e.g. pure ViT/Swin)."""
    layers = {
        "resnet50": lambda m: m.layer4,
        "densenet121": lambda m: m.features,
        "efficientnet_b0": lambda m: m.conv_head,
        "cytofusion": lambda m: m.cnn_proj,
    }
    fn = layers.get(name)
    return fn(model) if fn else None


class GradCAM:
    """Grad-CAM: L = ReLU( sum_k a_k * A^k ),  a_k = mean_ij dY_c / dA^k_ij"""

    def __init__(self, model, layer):
        self.model, self.act, self.grad = model, None, None
        self.h = layer.register_forward_hook(self._hook)

    def _hook(self, module, inp, out):
        self.act = out.detach().clone()
        out.register_hook(lambda g: setattr(self, "grad", g.detach()))

    def __call__(self, x, cls=None):
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            x = x.clone().requires_grad_(True)
            out = self.model(x)
            cls = int(out.argmax(1).item()) if cls is None else cls
            out[0, cls].backward()
        w = self.grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.act).sum(1)).squeeze(0)
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam.cpu().numpy(), cls

    def remove(self):
        self.h.remove()
