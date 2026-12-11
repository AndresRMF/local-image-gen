"""Prueba de Qwen-Image-2.1 (base, BF16 original) por etapas en la GPU 0.

Etapa 1: el codificador Qwen3-VL-8B (bf16, 17,5 GB) codifica TODOS los prompts del lote
         (con sus imágenes de referencia) y se libera.
Etapa 2: el DiT BF16 + VAE generan cada imagen con las codificaciones guardadas.

Uso: .venv/bin/python gen.py jobs.json   (lista de {name, prompt, images?, w?, h?, seed?, sigmas?})
Cada resultado: out/<name>.png + out/<name>.json (prompt, semilla, tiempos).
"""
import gc
import json
import os
import sys
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"  # índices iguales a nvidia-smi
# FORZADO, no setdefault: la shell de la plataforma hereda CUDA_VISIBLE_DEVICES=1 (producción) y
# con setdefault el banco corría en la GPU 1 junto a Gemma (2026-11-11).
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("IMAGEGEN_GPU", "0")
import torch
from PIL import Image

from diffusers import QwenImage21Pipeline, QwenImage21Transformer2DModel
from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_dimensions

HERE = os.path.dirname(os.path.abspath(__file__))
# Sólo el modelo base original (2026-11-10): DiT BF16 de Qwen/Qwen-Image-2.1, codificador
# Qwen3-VL-8B bf16 y VAE (F32 en disco, se carga en bf16). Turbo y GGUF Q8 se quitaron.
BASE = os.path.join(HERE, "models/base")
NOMBRE = "Qwen-Image-2.1 base BF16"
VAE32 = os.environ.get("VAE32", "0") == "1"  # VAE F32 + DiT BF16 no caben en el decode
OUT = os.path.join(HERE, "out")
DT = torch.bfloat16


def vram():
    free, total = torch.cuda.mem_get_info()
    return round((total - free) / 2**30, 1)  # GB usados en TODA la GPU (Gemma incluida)


import threading
_PICO = {"gb": 0.0}


def _muestrear():  # pico real de la GPU entera (lo que ve nvidia-smi), cada 0,1 s
    while True:
        _PICO["gb"] = max(_PICO["gb"], vram())
        time.sleep(0.1)


def pico_gpu(reset=False):
    v = _PICO["gb"]
    if reset:
        _PICO["gb"] = vram()
    return v


def peak():
    return round(torch.cuda.max_memory_allocated() / 2**30, 1)  # GB de este proceso


def fast_patch_embed(text_encoder):
    # Conv3d con kernel == stride = una matmul por parche; el camino bf16 de cuDNN cuesta ~30 s
    # por imagen (truco del Space de Viggle, bit a bit igual).
    pe = text_encoder.model.visual.patch_embed
    proj = pe.proj

    def fwd(h):
        w = proj.weight.reshape(proj.weight.shape[0], -1)
        return h.to(w.dtype).flatten(1) @ w.T + proj.bias

    pe.forward = fwd


def prep_images(pipe, paths, output_resolution=1024):
    """La misma redimensión que hace __call__, para que el codificador vea lo mismo."""
    if not paths:
        return None, None
    raw, resized = [], []
    for p in paths:
        img = Image.open(p)
        if img.mode != "RGBA":
            img = img.convert("RGBA")
        w, h, _ = calculate_dimensions(output_resolution * output_resolution, img.width / img.height)
        raw.append(img)
        resized.append(pipe.image_processor.resize(img, width=w, height=h))
    return raw, resized


def main(jobs_path):
    jobs = json.load(open(jobs_path))
    os.makedirs(OUT, exist_ok=True)
    t = {}
    print(f"VRAM al empezar (GPU {os.environ['CUDA_VISIBLE_DEVICES']}): {vram()} GB", flush=True)
    threading.Thread(target=_muestrear, daemon=True).start()

    # ---- etapa 1: codificador ----
    t0 = time.time()
    extra = {}
    if VAE32:  # cargarlo aparte: from_pretrained(dtype=bf16) lo bajaría a bf16
        from diffusers import AutoencoderKLQwenImage21
        extra["vae"] = AutoencoderKLQwenImage21.from_pretrained(BASE, subfolder="vae", torch_dtype=torch.float32)
    pipe = QwenImage21Pipeline.from_pretrained(BASE, transformer=None, dtype=DT, device_map="cuda", **extra)
    print(f"modelo: {NOMBRE} · VAE {'F32' if VAE32 else 'BF16'}", flush=True)
    if os.environ.get("FAST_PATCH") == "1":  # 2026-11-10: cambia los embeddings un 27 % → apagado
        fast_patch_embed(pipe.text_encoder)
    t["carga_codificador_s"] = round(time.time() - t0, 1)
    print(f"codificador cargado en {t['carga_codificador_s']} s · VRAM {vram()} GB", flush=True)

    enc = []
    for j in jobs:
        t1 = time.time()
        raw, resized = prep_images(pipe, j.get("images"), j.get("cond_res", 1024))
        cod = {}
        with torch.no_grad():
            for p in [j["prompt"]] + ([j.get("neg", " ")] if j.get("cfg", 1) > 1 else []):
                cod[p] = pipe.encode_prompt(prompt=p, image=resized, device="cuda")
        enc.append((raw, cod))
        j["_t_codificar_s"] = round(time.time() - t1, 2)
        print(f"  codificado {j['name']} en {j['_t_codificar_s']} s", flush=True)
    t["pico_codificador_gb"] = peak()
    t["pico_gpu_codificador_gb"] = pico_gpu(reset=True)

    pipe.text_encoder = None
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    print(f"codificador liberado · VRAM {vram()} GB", flush=True)

    # ---- etapa 2: DiT BF16 + VAE ----
    t0 = time.time()
    tr = QwenImage21Transformer2DModel.from_pretrained(BASE, subfolder="transformer", torch_dtype=DT)
    # el VAE F32 entrega latentes float; el DiT bf16 (sin GGUFLinear que convierta) los quiere en bf16
    tr.register_forward_pre_hook(lambda m, a, k: (tuple(x.to(DT) if torch.is_tensor(x) and x.is_floating_point() else x for x in a),
                                                  {n: (v.to(DT) if torch.is_tensor(v) and v.is_floating_point() else v) for n, v in k.items()}), with_kwargs=True)
    pipe.transformer = tr.to("cuda")
    if VAE32:
        pipe.vae.to("cuda", torch.float32)
        enc_orig = pipe.vae.encode
        pipe.vae.encode = lambda x, *a, **k: enc_orig(x.float(), *a, **k)
    else:
        pipe.vae.to("cuda")
    # sin tiling: con tiling las ediciones salían sobresaturadas y con cuadrícula
    t["carga_dit_s"] = round(time.time() - t0, 1)
    print(f"DiT BF16 cargado en {t['carga_dit_s']} s · VRAM {vram()} GB", flush=True)

    for j, (raw, e) in zip(jobs, enc):
        pipe.encode_prompt = lambda *a, _e=e, **k: _e[k["prompt"]]  # la codificación de la etapa 1
        if raw:
            w, h, _ = calculate_dimensions(1024 * 1024, raw[0].width / raw[0].height)
        else:
            w, h = 1024, 1024
        w, h = j.get("w", w), j.get("h", h)
        seed = j.get("seed", 42)
        kw = {}
        if j.get("sigmas"):
            kw["sigmas"] = j["sigmas"]
        kw["num_inference_steps"] = j.get("steps", 40)
        # prueba 2026-11-10: calendario sin el estirón final a 0,02 (ComfyUI no lo tiene)
        from diffusers import FlowMatchEulerDiscreteScheduler
        if not hasattr(pipe, "_sched_cfg"):
            pipe._sched_cfg = dict(pipe.scheduler.config)
        pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(
            pipe._sched_cfg, **({"shift_terminal": None} if j.get("no_terminal") else {}))
        if j.get("cfg", 1) > 1:
            kw.update(true_cfg_scale=j["cfg"], negative_prompt=j.get("neg", " "))
        lora = j.get("lora")
        if lora:  # loras/diffusers/<nombre>.safetensors (convert_lora.py); se quita al terminar el trabajo
            pipe.load_lora_weights(os.path.join(HERE, "loras/diffusers"), weight_name=lora + ".safetensors", adapter_name=lora)
            pipe.set_adapters([lora], adapter_weights=[j.get("lora_scale", 1.0)])
            n = sum(1 for m in pipe.transformer.modules() if hasattr(m, "lora_A") and lora in m.lora_A)
            print(f"  LoRA {lora} ×{j.get('lora_scale', 1.0)}: {n} capas", flush=True)
        if w * h > 1600 * 1600:
            pipe.vae.enable_tiling()  # el decode de 2048² no cabe al lado de Gemma
        else:
            pipe.vae.disable_tiling()
        torch.cuda.synchronize()
        t1 = time.time()
        img = pipe(prompt=j["prompt"], image=raw, width=w, height=h, 
                   generator=torch.Generator("cuda").manual_seed(seed), use_kv_cache=j.get("kv", True), output_resolution=j.get("cond_res", 1024), **kw).images[0]
        torch.cuda.synchronize()
        dt = round(time.time() - t1, 2)
        if lora:
            pipe.delete_adapters(lora)
        img.save(os.path.join(OUT, j["name"] + ".png"))
        meta = {k: v for k, v in j.items() if not k.startswith("_")}
        meta.update(seed=seed, w=w, h=h, t_codificar_s=j["_t_codificar_s"], t_generar_s=dt,
                    modelo=NOMBRE, vae="F32" if VAE32 else "BF16")
        json.dump(meta, open(os.path.join(OUT, j["name"] + ".json"), "w"), ensure_ascii=False, indent=1)
        print(f"  {j['name']}: {w}x{h} en {dt} s · pico DiT {peak()} GB · pico GPU {pico_gpu()} GB", flush=True)

    t["pico_dit_gb"] = peak()
    t["pico_gpu_dit_gb"] = pico_gpu()
    print("RESUMEN", json.dumps(t), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
