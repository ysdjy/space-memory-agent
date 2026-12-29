# -*- coding: utf-8 -*-
"""外观特征:把一小块画面变成一串数(冻结的 DINOv2),用来判断「是不是同一样东西」「还在不在」。"""
import numpy as np, cv2
class Features:
    def __init__(self, device="cuda:0", name="facebook/dinov2-base"):
        import torch
        from transformers import AutoModel
        self.torch = torch; self.dev = device; self.dt = torch.float16 if device.startswith("cuda") else torch.float32
        self.m = AutoModel.from_pretrained(name, torch_dtype=self.dt).to(device).eval()
        self.mean = torch.tensor([.485, .456, .406], device=device).view(1, 3, 1, 1); self.std = torch.tensor([.229, .224, .225], device=device).view(1, 3, 1, 1)
    def __call__(self, crops):
        if not len(crops): return np.zeros((0, 1536), np.float32)
        torch = self.torch; x = np.stack([cv2.resize(c, (224, 224), interpolation=cv2.INTER_AREA) for c in crops])
        with torch.no_grad():
            x = torch.from_numpy(x).to(self.dev).permute(0, 3, 1, 2).float() / 255.; h = self.m(pixel_values=((x - self.mean) / self.std).to(self.dt)).last_hidden_state.float()
            return torch.cat([h[:, 0], h[:, 1:].mean(1)], 1).cpu().numpy()
def crop(rgb, box, pad=0.12):
    x1, y1, x2, y2 = box; w, h = x2 - x1, y2 - y1; H, W = rgb.shape[:2]
    a, b, c, d = int(max(0, x1 - pad * w)), int(max(0, y1 - pad * h)), int(min(W, x2 + pad * w)), int(min(H, y2 + pad * h))
    return rgb[b:max(d, b + 2), a:max(c, a + 2)]
