import copy
import gc
import os
import sys

import coremltools as ct
import numpy as np
import torch
from diffusers import UNet2DConditionModel
from diffusers.models.autoencoders.vae import Decoder
from huggingface_hub import hf_hub_download
from PIL import Image
from skimage import data

REPO = "Manojb/stable-diffusion-2-1-base"
STREAM_SCALE = 8.0
TEST_IMAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "testdaten", "selbsttest-eingang.jpg")
TILES_X = [0, 109, 218, 327]
TILES_Y = [0, 96, 191, 287, 382, 478]
ADC_REPO = "Guaishou74851/AdcSR"
LR = 128
SCALE = 4


class Wrapper(torch.nn.Module):
    def __init__(self, body):
        super().__init__()
        self.body = body

    def forward(self, image):
        x = image * 2 - 1
        y = self.body(x)
        return (y.clamp(-1, 1) + 1) * 127.5


def calibration_samples():
    from skimage import data as sk

    names = ["astronaut", "camera", "coffee", "chelsea", "rocket"]
    out = []
    for n in names:
        arr = getattr(sk, n)()
        im = Image.fromarray(arr).convert("RGB").resize((LR * SCALE, LR * SCALE), Image.BICUBIC).resize((LR, LR), Image.BICUBIC)
        t = torch.from_numpy(np.asarray(im).astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
        out.append(t)
    out.append(out[0] * 0.3)
    rng = np.random.default_rng(1)
    noisy = (out[0] + torch.from_numpy(rng.normal(0, 0.08, out[0].shape).astype(np.float32))).clamp(0, 1)
    out.append(noisy)
    return out


def calibrate_norm_scales(model, samples, margin=1.5, target=16.0):
    peaks = {}
    hooks = []

    def make(name):
        def pre(module, inputs):
            peak = float(inputs[0].detach().abs().max())
            peaks[name] = max(peaks.get(name, 0.0), peak)
        return pre

    for name, module in model.named_modules():
        if isinstance(module, (torch.nn.GroupNorm, torch.nn.LayerNorm)):
            hooks.append(module.register_forward_pre_hook(make(name)))
    with torch.no_grad():
        for sample in samples:
            model(sample)
    for h in hooks:
        h.remove()
    ks = {name: max(32.0, peak * margin / target) for name, peak in peaks.items()}
    biggest = sorted(ks.items(), key=lambda kv: -kv[1])[:6]
    print("Normierungsteiler (größte):", [(n, round(k)) for n, k in biggest], flush=True)
    return ks


def scale_decoder_stream(model, s):
    body = model.body
    up = body[3].upsamplers[0].conv
    last = body[4]
    norm_out = body[5]
    assert isinstance(up, torch.nn.Conv2d)
    assert isinstance(norm_out, torch.nn.GroupNorm)
    assert getattr(last, "upsamplers", None) is None
    with torch.no_grad():
        up.weight.div_(s)
        up.bias.div_(s)
        for i, res in enumerate(last.resnets):
            assert float(res.output_scale_factor) == 1.0
            assert res.upsample is None and res.downsample is None and res.time_emb_proj is None
            res.norm1.eps = res.norm1.eps / (s * s)
            res.conv2.weight.div_(s)
            res.conv2.bias.div_(s)
            if res.conv_shortcut is not None:
                res.conv_shortcut.bias.div_(s)
            else:
                assert i > 0
        norm_out.eps = norm_out.eps / (s * s)
    print(f"Restpfad der letzten Decoder-Stufe um 1/{s:g} skaliert", flush=True)


def to_tensor(im):
    return torch.from_numpy(np.asarray(im.convert("RGB")).astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)


def to_image(t):
    return Image.fromarray(t[0].permute(1, 2, 0).clamp(0, 255).round().numpy().astype(np.uint8))


def test_tiles():
    from PIL import ImageDraw

    out = []
    if os.path.exists(TEST_IMAGE):
        img = Image.open(TEST_IMAGE).convert("RGB")
        for r, y in enumerate(TILES_Y):
            for c, x in enumerate(TILES_X):
                out.append((f"foto-{r}-{c}", img.crop((x, y, x + LR, y + LR))))
    yy, xx = np.mgrid[0:LR, 0:LR]
    checker = (((xx // 8) + (yy // 8)) % 2 * 255).astype(np.uint8)
    out.append(("schach", Image.fromarray(np.stack([checker] * 3, -1))))
    stripes = ((xx % 2) * 255).astype(np.uint8)
    out.append(("streifen", Image.fromarray(np.stack([stripes] * 3, -1))))
    out.append(("weiss", Image.new("RGB", (LR, LR), (255, 255, 255))))
    out.append(("schwarz", Image.new("RGB", (LR, LR), (0, 0, 0))))
    rng = np.random.default_rng(7)
    out.append(("rauschen", Image.fromarray(rng.integers(0, 256, (LR, LR, 3), dtype=np.uint8))))
    blocks = np.zeros((LR, LR, 3), np.uint8)
    blocks[: LR // 2, : LR // 2] = (255, 0, 0)
    blocks[: LR // 2, LR // 2 :] = (0, 255, 0)
    blocks[LR // 2 :, : LR // 2] = (0, 0, 255)
    blocks[LR // 2 :, LR // 2 :] = (255, 255, 0)
    out.append(("farben", Image.fromarray(blocks)))
    text = Image.new("RGB", (LR, LR), (250, 250, 245))
    d = ImageDraw.Draw(text)
    for i in range(8):
        d.text((4, 4 + i * 15), "Disneyland 0123 ABC xyz", fill=(10, 10, 10))
    out.append(("text", text))
    sun = np.full((LR, LR, 3), 30, np.uint8)
    sun[(xx - 64) ** 2 + (yy - 64) ** 2 < 900] = 255
    out.append(("gegenlicht", Image.fromarray(sun)))
    return out


def stream_peaks(model, samples):
    peaks = {}
    hooks = []

    def make(name):
        def post(module, inputs, output):
            t = output if torch.is_tensor(output) else None
            if t is not None:
                v = float(t.detach().abs().max())
                if v > peaks.get(name, (0.0, ""))[0]:
                    peaks[name] = (v, current[0])
        return post

    current = [""]
    for name, module in model.named_modules():
        if name and name != "body":
            hooks.append(module.register_forward_hook(make(name)))
    with torch.no_grad():
        for label, t in samples:
            current[0] = label
            model(t)
    for h in hooks:
        h.remove()
    top = sorted(peaks.items(), key=lambda kv: -kv[1][0])[:10]
    for name, (v, label) in top:
        print(f"  Spitze {v:10.1f} in {name} ({label})", flush=True)
    return top[0][1][0] if top else 0.0


def build(adc_dir):
    sys.path.insert(0, adc_dir)
    from model import Net

    unet = UNet2DConditionModel.from_pretrained(REPO, subfolder="unet")
    decoder = Decoder(
        in_channels=4,
        out_channels=3,
        up_block_types=["UpDecoderBlock2D" for _ in range(4)],
        block_out_channels=[64, 128, 256, 256],
        layers_per_block=2,
        norm_num_groups=32,
        act_fn="silu",
        norm_type="group",
        mid_block_add_attention=True,
    )
    half = hf_hub_download(ADC_REPO, "weight/pretrained/halfDecoder.ckpt")
    state = torch.load(half, map_location="cpu", weights_only=False)["state_dict"]
    decoder.load_state_dict({k.replace("decoder.", ""): v for k, v in state.items() if "decoder" in k}, strict=True)

    net = Net(unet, copy.deepcopy(decoder))
    weights = hf_hub_download(ADC_REPO, "weight/net_params_200.pkl")
    state = torch.load(weights, map_location="cpu", weights_only=False)
    state = {k[len("module."):] if k.startswith("module.") else k: v for k, v in state.items()}
    print("Gewichte laden:", net.load_state_dict(state, strict=True))
    del state

    body = torch.nn.Sequential(net, *decoder.up_blocks, decoder.conv_norm_out, decoder.conv_act, decoder.conv_out)
    return Wrapper(body).eval()


def main():
    import safe_fp16

    adc_dir, out_dir, ref_dir = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(ref_dir, exist_ok=True)
    torch.set_grad_enabled(False)

    model = build(adc_dir)
    print("Parameter (Mio):", round(sum(p.numel() for p in model.parameters()) / 1e6, 1))

    hr = Image.fromarray(data.astronaut()).convert("RGB").resize((LR * SCALE, LR * SCALE), Image.BICUBIC)
    lr = hr.resize((LR, LR), Image.BICUBIC)
    hr.save(os.path.join(ref_dir, "hr.png"))
    lr.save(os.path.join(ref_dir, "input.png"))
    sample = torch.from_numpy(np.asarray(lr).astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    reference = model(sample)
    print("Ausgabeform:", tuple(reference.shape))
    Image.fromarray(reference[0].permute(1, 2, 0).clamp(0, 255).numpy().astype(np.uint8)).save(os.path.join(ref_dir, "torch_out.png"))

    tiles = test_tiles()
    tile_dir = os.path.join(ref_dir, "kacheln")
    os.makedirs(tile_dir, exist_ok=True)
    for label, im in tiles:
        im.save(os.path.join(tile_dir, f"{label}-ein.png"))
        to_image(model(to_tensor(im))).save(os.path.join(tile_dir, f"{label}-torch.png"))
    print("Referenzkacheln:", len(tiles), flush=True)

    scale_decoder_stream(model, STREAM_SCALE)
    scaled = model(sample)
    print("Abweichung nach Skalierung (0..255):", float((scaled - reference).abs().mean()), flush=True)
    samples = [(f"kalibrierung-{i}", t) for i, t in enumerate(calibration_samples())] + [(label, to_tensor(im)) for label, im in tiles]
    print("Größte Aktivierungen nach Skalierung (fp16-Grenze 65504):", flush=True)
    worst = stream_peaks(model, samples)
    print("WARNUNG: Aktivierung nah an der fp16-Grenze" if worst > 32000 else "Abstand zur fp16-Grenze ausreichend", flush=True)

    ks = calibrate_norm_scales(model, calibration_samples() + [t for _, t in samples[-len(tiles):]])
    print("überlaufsichere Normierungen:", safe_fp16.make_norms_safe(model, ks))
    attention = 0
    for name, module in model.named_modules():
        if hasattr(module, "set_processor"):
            head_dim = module.to_k.out_features // module.heads
            exact = head_dim ** -0.5
            if abs(exact - float(module.scale)) > 1e-9:
                print(f"Attention-Skala {name}: {float(module.scale):.4f} auf {exact:.4f} (Köpfe {module.heads}, Kopfgröße {head_dim})", flush=True)
                module.scale = exact
            module.set_processor(safe_fp16.SafeAttnProcessor())
            attention += 1
    print("Attention-Schichten umgestellt:", attention)
    check = model(sample)
    print("Abweichung nach Umbau (0..255):", float((check - reference).abs().mean()))

    traced = torch.jit.trace(model, sample, check_trace=False)
    del model
    gc.collect()

    ml = ct.convert(
        traced,
        convert_to="mlprogram",
        inputs=[ct.ImageType(name="image", shape=(1, 3, LR, LR), scale=1 / 255.0, color_layout=ct.colorlayout.RGB)],
        outputs=[ct.ImageType(name="output", color_layout=ct.colorlayout.RGB)],
        minimum_deployment_target=ct.target.iOS18,
        compute_precision=ct.precision.FLOAT16,
    )
    del traced
    gc.collect()
    ml.short_description = "AdcSR one-step real-world super resolution, 128 px in, 512 px out, overflow-safe fp16"
    ml.save(os.path.join(out_dir, "fp16.mlpackage"))
    print("fp16 gespeichert")

    config = ct.optimize.coreml.OptimizationConfig(
        global_config=ct.optimize.coreml.OpLinearQuantizerConfig(mode="linear_symmetric", weight_threshold=2048)
    )
    quantized = ct.optimize.coreml.linear_quantize_weights(ml, config)
    quantized.short_description = ml.short_description
    quantized.save(os.path.join(out_dir, "int8.mlpackage"))
    print("int8 gespeichert")


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(__file__))
    main()
