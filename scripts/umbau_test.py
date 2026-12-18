import copy
import os
import sys

import numpy as np
import torch
from PIL import Image
from skimage import data

sys.path.insert(0, os.path.dirname(__file__))
import convert_adcsr as ca
import safe_fp16


def main():
    torch.set_grad_enabled(False)
    base = ca.build(sys.argv[1])
    hr = Image.fromarray(data.astronaut()).convert("RGB").resize((512, 512), Image.BICUBIC)
    sample = ca.to_tensor(hr.resize((128, 128), Image.BICUBIC))
    tile = ca.to_tensor(Image.open(ca.TEST_IMAGE).convert("RGB").crop((109, 191, 237, 319)))
    ref = base(sample)
    ref_tile = base(tile)
    ks = ca.calibrate_norm_scales(base, ca.calibration_samples())

    def report(label, model):
        a = float((model(sample) - ref).abs().mean())
        b = float((model(tile) - ref_tile).abs().mean())
        print(f"{label}: Astronaut {a:.3f}, Fotokachel {b:.3f}", flush=True)

    m = copy.deepcopy(base)
    for mod in m.modules():
        if hasattr(mod, "set_processor"):
            mod.set_processor(safe_fp16.SafeAttnProcessor())
    report("nur Attention-Prozessor", m)
    del m

    m = copy.deepcopy(base)
    safe_fp16.make_norms_safe(m, ks)
    report("nur sichere Normierungen (eps mit Untergrenze)", m)
    for mod in m.modules():
        if isinstance(mod, (safe_fp16.SafeGroupNorm, safe_fp16.SafeLayerNorm)):
            pass
    del m

    m = copy.deepcopy(base)
    safe_fp16.make_norms_safe(m, ks)
    originals = {n: x for n, x in base.named_modules() if isinstance(x, (torch.nn.GroupNorm, torch.nn.LayerNorm))}
    for n, mod in m.named_modules():
        if isinstance(mod, (safe_fp16.SafeGroupNorm, safe_fp16.SafeLayerNorm)):
            k = 1.0 / mod.inv
            mod.eps = originals[n].eps / (k * k)
    report("sichere Normierungen mit exaktem eps", m)
    del m

    m = copy.deepcopy(base)
    for n, mod in m.named_modules():
        if isinstance(mod, (torch.nn.GroupNorm, torch.nn.LayerNorm)):
            pass
    counts = {}
    for n, mod in base.named_modules():
        if isinstance(mod, torch.nn.GroupNorm):
            counts["GroupNorm eps " + str(mod.eps)] = counts.get("GroupNorm eps " + str(mod.eps), 0) + 1
        if isinstance(mod, torch.nn.LayerNorm):
            counts["LayerNorm eps " + str(mod.eps)] = counts.get("LayerNorm eps " + str(mod.eps), 0) + 1
    print("Normierungen:", counts, flush=True)
    procs = {}
    for n, mod in base.named_modules():
        if hasattr(mod, "processor"):
            key = type(mod.processor).__name__ + (" kreuz" if getattr(mod, "is_cross_attention", False) else "")
            procs[key] = procs.get(key, 0) + 1
    print("Attention-Prozessoren original:", procs, flush=True)
    for n, mod in base.named_modules():
        if hasattr(mod, "processor"):
            print("Beispiel", n, "heads", mod.heads, "scale", mod.scale, "norm_q", getattr(mod, "norm_q", None), "residual", mod.residual_connection, "rescale", mod.rescale_output_factor, flush=True)
            break


if __name__ == "__main__":
    main()
