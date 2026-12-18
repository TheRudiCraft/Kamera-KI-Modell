import glob
import json
import os
import sys
import time

import coremltools as ct
import numpy as np
from PIL import Image


def psnr(a, b):
    mse = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
    return float(10 * np.log10(255 * 255 / max(mse, 1e-6)))


def extreme(arr):
    lum = arr.astype(np.float32).mean(axis=2)
    return float(((lum <= 2) | (lum >= 253)).mean())


def main():
    package, ref_dir, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(out_dir, exist_ok=True)
    model = ct.models.MLModel(package, compute_units=ct.ComputeUnit.CPU_ONLY)
    tile_dir = os.path.join(ref_dir, "kacheln")
    rows = []
    for path in sorted(glob.glob(os.path.join(tile_dir, "*-ein.png"))):
        label = os.path.basename(path)[: -len("-ein.png")]
        source = Image.open(path).convert("RGB")
        ref = np.asarray(Image.open(os.path.join(tile_dir, f"{label}-torch.png")).convert("RGB"))
        begin = time.time()
        out = model.predict({"image": source})["output"]
        arr = np.asarray(out.convert("RGB")) if isinstance(out, Image.Image) else np.asarray(out).astype(np.uint8)
        seconds = time.time() - begin
        value = psnr(arr, ref)
        ext, ext_ref = extreme(arr), extreme(ref)
        broken = value < 20 or ext - ext_ref > 0.2
        rows.append({"kachel": label, "psnr": round(value, 2), "extrem": round(ext, 3), "extrem_referenz": round(ext_ref, 3), "sekunden": round(seconds, 1), "kaputt": broken})
        print(f"{label}: PSNR {value:.1f} dB, extrem {ext:.3f} (Referenz {ext_ref:.3f}), {seconds:.1f} s{'  KAPUTT' if broken else ''}", flush=True)
        Image.fromarray(arr.astype(np.uint8)).save(os.path.join(out_dir, f"{label}.png"))
    values = sorted(r["psnr"] for r in rows)
    bad = [r["kachel"] for r in rows if r["kaputt"]]
    summary = {
        "kacheln": len(rows),
        "kaputt": len(bad),
        "kaputte": bad,
        "psnr_min": values[0] if values else None,
        "psnr_median": values[len(values) // 2] if values else None,
    }
    print("ERGEBNIS:", json.dumps(summary), flush=True)
    with open(os.path.join(out_dir, "kacheln.json"), "w") as f:
        json.dump({"zusammenfassung": summary, "kacheln": rows}, f, indent=2)


if __name__ == "__main__":
    main()
