import asyncio
import sys

import coremltools as ct
import numpy as np
from PIL import Image

TILES_X = [0, 109, 218, 327]
TILES_Y = [0, 96, 191, 287, 382, 478]


def tiles(path):
    img = Image.open(path).convert("RGB")
    out = []
    for r, y in enumerate(TILES_Y):
        for c, x in enumerate(TILES_X):
            out.append(((r, c), img.crop((x, y, x + 128, y + 128))))
    return out


def broken(result):
    arr = np.asarray(result.convert("RGB")).astype(np.float32)
    lum = arr.mean(axis=2)
    return float(((lum <= 2) | (lum >= 253)).mean()), float(lum.mean())


async def main():
    package, image_path = sys.argv[1], sys.argv[2]
    model = ct.models.MLModel(package, compute_units=ct.ComputeUnit.CPU_ONLY)
    failing = []
    for (r, c), tile in tiles(image_path):
        out = model.predict({"image": tile})["output"]
        extreme, mean = broken(out)
        flag = extreme > 0.9
        print(f"Kachel {r}/{c}: extrem {extreme:.3f}, Helligkeit {mean:.1f}{' KAPUTT' if flag else ''}", flush=True)
        if flag:
            failing.append(((r, c), tile))
    print(f"{len(failing)} von {len(TILES_X) * len(TILES_Y)} Kacheln kaputt", flush=True)
    if not failing:
        return
    from coremltools.models.ml_program.experimental.debugging_utils import MLModelValidator
    validator = MLModelValidator(model=model, compute_unit=ct.ComputeUnit.CPU_ONLY)
    for (r, c), tile in failing[:2]:
        print(f"Suche NaN-Quelle für Kachel {r}/{c}", flush=True)
        try:
            ops = await validator.find_failing_ops_with_nan_output(inputs={"image": tile})
            for op in ops[:10]:
                print("  NaN:", op, flush=True)
        except Exception as e:
            print("  NaN-Suche Fehler:", repr(e), flush=True)
        try:
            ops = await validator.find_failing_ops_with_infinite_output(inputs={"image": tile})
            for op in ops[:10]:
                print("  Unendlich:", op, flush=True)
        except Exception as e:
            print("  Unendlich-Suche Fehler:", repr(e), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
