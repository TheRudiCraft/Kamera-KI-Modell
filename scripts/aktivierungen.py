import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
import convert_adcsr as ca
import safe_fp16

LOGITS = {}


class TracingAttn(safe_fp16.SafeAttnProcessor):
    def __init__(self, name):
        self.name = name

    def __call__(self, attn, hidden_states, *args, **kwargs):
        original = torch.matmul

        def traced(a, b):
            out = original(a, b)
            LOGITS[self.name] = max(LOGITS.get(self.name, 0.0), float(out.detach().abs().max()))
            return out

        torch.matmul = traced
        try:
            return super().__call__(attn, hidden_states, *args, **kwargs)
        finally:
            torch.matmul = original


def main():
    adc_dir, img_path = sys.argv[1], sys.argv[2]
    torch.set_grad_enabled(False)
    model = ca.build(adc_dir)
    ks = ca.calibrate_norm_scales(model, ca.calibration_samples())
    safe_fp16.make_norms_safe(model, ks)
    for name, module in model.named_modules():
        if hasattr(module, "set_processor"):
            module.set_processor(TracingAttn(name))
    img = Image.open(img_path).convert("RGB")
    tiles = [("0/0 kaputt", 0, 0), ("2/1 kaputt", 109, 191), ("4/0 kaputt", 0, 382), ("0/1 gut", 109, 0), ("1/1 gut", 109, 96), ("4/1 gut", 109, 382)]
    peaks_in = {}
    peaks_out = {}

    def hook(name):
        def f(mod, inp, out):
            if isinstance(inp, tuple) and inp and torch.is_tensor(inp[0]):
                peaks_in[name] = max(peaks_in.get(name, 0.0), float(inp[0].detach().abs().max()))
            t = out if torch.is_tensor(out) else (out[0] if isinstance(out, (tuple, list)) and out and torch.is_tensor(out[0]) else None)
            if t is not None:
                peaks_out[name] = max(peaks_out.get(name, 0.0), float(t.detach().abs().max()))
        return f

    for n, m in model.named_modules():
        if n:
            m.register_forward_hook(hook(n))
    summary = {}
    for label, x, y in tiles:
        peaks_in.clear()
        peaks_out.clear()
        LOGITS.clear()
        arr = np.asarray(img.crop((x, y, x + 128, y + 128))).astype(np.float32) / 255.0
        t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
        out = model(t)
        print(f"== Kachel {label}: Ausgabe {float(out.min()):.1f} bis {float(out.max()):.1f}", flush=True)
        top = sorted(peaks_out.items(), key=lambda kv: -kv[1])[:12]
        for n, v in top:
            print(f"   aus {v:12.1f}  {n}", flush=True)
        top_in = sorted(peaks_in.items(), key=lambda kv: -kv[1])[:6]
        for n, v in top_in:
            print(f"   ein {v:12.1f}  {n}", flush=True)
        top_l = sorted(LOGITS.items(), key=lambda kv: -kv[1])[:6]
        for n, v in top_l:
            print(f"   matmul {v:12.1f}  {n}", flush=True)
        summary[label] = dict(peaks_out)
        summary[label].update({"matmul:" + k: v for k, v in LOGITS.items()})
    print("== Module über 60000 nur bei kaputten Kacheln:", flush=True)
    bad = [k for k in summary if "kaputt" in k]
    good = [k for k in summary if "gut" in k]
    names = set().union(*[summary[k].keys() for k in summary])
    rows = []
    for n in names:
        b = max(summary[k].get(n, 0.0) for k in bad)
        g = max(summary[k].get(n, 0.0) for k in good)
        if b > 30000:
            rows.append((b, g, n))
    for b, g, n in sorted(rows, reverse=True)[:40]:
        print(f"   kaputt {b:12.1f} gut {g:12.1f}  {n}", flush=True)


if __name__ == "__main__":
    main()
