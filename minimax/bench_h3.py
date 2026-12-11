"""Banco MiniMax-H3-Image (ComfyUI :8188, GPU 0) con los mismos casos que Qwen.

Uso: .venv/bin/python -I minimax/bench_h3.py [caso ...]   (ComfyUI ya corriendo: minimax/run_comfy.sh)
Cada resultado: out/h3/C_h3_<caso>.png + .json (prompt, tamaño, segundos, pico de VRAM GPU 0, RAM mínima libre).
"""
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request

URL = "http://127.0.0.1:8188"
OUT = os.path.expanduser("~/ImageGen/out/h3")
DIT = "minimax_h3_image_pruned_int8_convrot.safetensors"
TE = "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
VAE = "minimax_h3_image_vae_fp16.safetensors"
AREA = 2048 * 2048  # el modelo está afinado para ~4 MP


def fit(w, h, area=AREA):
    s = math.sqrt(area / (w * h))
    return max(32, round(w * s / 32) * 32), max(32, round(h * s / 32) * 32)


LETRERO = ('A hand-painted wooden sign hanging outside a small coffee shop in Cali, Colombia, at golden hour. '
           'The sign reads "Café La Ermita" in large cream serif letters, and below in smaller letters '
           '"tinto · pandebono · desde 1987". Bougainvillea flowers around the door, warm light, photorealistic, 35mm photo')
CASES = {
    "G1_taza": dict(prompt="A ceramic coffee cup with latte art on a wooden table, morning window light, photo", size=(2048, 2048)),
    "G2_letrero": dict(prompt=LETRERO, size=(2048, 2048)),
    "G3_retrato": dict(prompt="Portrait photograph of an elderly Colombian coffee farmer with a straw hat, deep wrinkles, kind smile, "
                       "standing among coffee plants on a misty mountain slope, soft overcast light, shallow depth of field, "
                       "85mm lens, natural skin texture.", size=fit(896, 1184)),
    "G4_escritorio": dict(prompt='Top-down photo of a wooden desk. On the left, a red ceramic mug of black coffee. In the center, an open '
                          'notebook with the handwritten text "Lista de compras: café, arepas, panela". On the right, exactly three '
                          'yellow pencils lying parallel to each other. In the top right corner, a small green succulent in a white '
                          'pot. Soft daylight, realistic.', size=(2048, 2048)),
    "E1_bus_nieve": dict(prompt="Edit <Picture 1>. Make it a snowy winter day: snow on the street, the bus roof and the sidewalk, "
                         "falling snow, cold overcast light. Keep the same composition.", images=["bus.jpg"], size=fit(810, 1080)),
    "E2_zidane_noche": dict(prompt="Edit <Picture 1>. Change the scene to night: dark room lit only by a warm desk lamp. Keep the same "
                            "people and composition.", images=["zidane.jpg"], size=fit(1280, 720)),
    "E3_letrero_traducir": dict(prompt="Edit <Picture 1>. Replace the text exactly as follows, keeping each line's font style, colour, "
                                'size and position: "tinto · pandebono · desde 1987" -> "coffee · cheese bread · since 1987". Keep '
                                '"Café La Ermita" unchanged and everything else exactly the same.', images=["01_letrero_cafe.png"],
                                size=(2048, 2048)),
    "E4_sin_flores": dict(prompt="Edit <Picture 1>. Remove all the bougainvillea flowers and leaves from the wall, leaving a clean "
                          "cream wall.", images=["01_letrero_cafe.png"], size=(2048, 2048)),
    "E5_taza_canela": dict(prompt="Edit <Picture 1>. Replace the latte art with a heart made of cinnamon powder and add a small "
                           "chocolate cookie on the saucer.", images=["taza.png"], size=(2048, 2048)),
    "E6_multi": dict(prompt="The farmer from <Picture 1> is standing in front of the coffee shop from <Picture 2>, holding a cup of "
                     "tinto, smiling at the camera. Keep his face and hat identical. Photorealistic.",
                     images=["02_retrato.png", "01_letrero_cafe.png"], size=fit(1024, 1280)),
    "E4b_sin_flores_preciso": dict(prompt="Keep everything in <Picture 1> exactly as it is: the hanging wooden sign with its text, the "
                                   "rope, the dark wooden door, the lanterns, the lighting and the framing. Only remove the "
                                   "bougainvillea flowers and their leaves, so the cream plaster wall behind them shows clean "
                                   "and plain where they were.", images=["01_letrero_cafe.png"], size=(2048, 2048)),
    "E6b_multi_preciso": dict(prompt="The elderly farmer from <Picture 1> (same face, same straw hat, same shirt) stands in front of the "
                              "coffee shop from <Picture 2>, holding a small cup of tinto and smiling at the camera. He stands "
                              "below and to the side of the hanging sign so the sign \"Café La Ermita\" stays fully visible "
                              "above him. Photorealistic.", images=["02_retrato.png", "01_letrero_cafe.png"],
                              size=fit(1024, 1280)),
    "E7_bus_quitar_mujer": dict(prompt="Keep everything in <Picture 1> exactly as it is, but remove the woman in the beige coat "
                                "walking in the foreground, and fill the space with the street and the bus behind her.",
                                images=["bus.jpg"], size=fit(810, 1080)),
    "E7b_bus_quitar_hombre": dict(prompt="Keep everything in <Picture 1> exactly as it is, but remove the man in the cream fleece coat "
                                  "and blue jeans on the left, and fill the space with the street and the bus behind him. Keep the "
                                  "other people unchanged.", images=["bus.jpg"], size=fit(810, 1080)),
    "E8_zidane_corbata": dict(prompt="Keep everything in <Picture 1> exactly as it is, but make the tie of the bald man on the "
                              "left bright red.", images=["zidane.jpg"], size=fit(1280, 720)),
    "E9_letrero_azul": dict(prompt="Keep everything in <Picture 1> exactly as it is, including the text and its letters, but "
                            "make the hanging sign painted blue wood instead of dark wood.", images=["01_letrero_cafe.png"],
                            size=(2048, 2048)),
    "N1_quitar_caja": dict(prompt="Remove the object marked with the red box from <Picture 1>, together with the red box itself, "
                           "and fill that area naturally with what would be behind it. Keep everything else exactly as it is.",
                           images=["lora_remover.png"], size=(2048, 2048)),
    "N2_garabato_caballo": dict(prompt="Replace the magenta scribble in <Picture 1> with a white horse grazing, matching the "
                                "scene's lighting and perspective, and remove the scribble lines. Keep everything else exactly "
                                "as it is.", images=["lora_doodle.png"], size=None),
    "N3_expandir": dict(prompt="Replace the solid gray areas in <Picture 1> with a seamless, natural continuation of the scene. "
                        "Keep the existing part of the picture exactly as it is.", images=["lora_outpaint.png"], size=None),
    "N4_restaurar": dict(prompt="Restore <Picture 1>: remove blur, noise and compression artifacts and recover sharp, natural "
                         "detail. Keep the same composition, the same person, face and colors.", images=["lora_restore.png"],
                         size=None),
    "N5_exposicion": dict(prompt="Correct the exposure of <Picture 1> to a balanced, neutral exposure with natural highlights and "
                          "shadows. Keep everything else exactly as it is.", images=["lora_exposure.png"], size=None),
    "N6_angulo": dict(prompt="Show the same man from <Picture 1> seen from his right side, a side view at eye level: same face, "
                      "same straw hat, same clothes, same misty coffee plantation setting.", images=["02_retrato.png"],
                      size=fit(896, 1184)),
    "N7_ruana": dict(prompt="Dress the man from <Picture 1> in the red and black striped wool ruana shown in <Picture 2>. Keep his "
                     "face, hair, hat, hands, pose and the background exactly the same.",
                     images=["02_retrato.png", "P01_ruana.png"], size=fit(896, 1184)),
    "G1_taza_16mp": dict(prompt="A ceramic coffee cup with latte art on a wooden table, morning window light, photo", size=(4096, 4096)),
}


def workflow(name, c, seed=42):
    if c.get("size") is None:
        from PIL import Image
        im = Image.open(os.path.expanduser("~/ImageGen/minimax/input/") + c["images"][0])
        c["size"] = fit(im.width, im.height)
    w, h = c["size"]
    wf = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": DIT, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": TE, "type": "minimax", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": VAE}},
        "5": {"class_type": "MiniMaxH3ImageConditioning",
              "inputs": {"clip": ["2", 0], "vae": ["3", 0], "prompt": c["prompt"], "width": w, "height": h}},
        "6": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["5", 0]}},
        "7": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "seed": seed, "steps": 6, "cfg": 1.0,
                                                   "sampler_name": "euler", "scheduler": "simple", "positive": ["5", 0],
                                                   "negative": ["6", 0], "latent_image": ["5", 1], "denoise": 1.0}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": f"tmp_{name}"}},
    }
    for i, img in enumerate(c.get("images", []), 1):
        wf[f"4{i}"] = {"class_type": "LoadImage", "inputs": {"image": img}}
        wf["5"]["inputs"][f"images.image_{i}"] = [f"4{i}", 0]
    return wf


def http(path, body=None):
    req = urllib.request.Request(URL + path, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


class Monitor(threading.Thread):
    """Pico de VRAM de la GPU 0 (nvidia-smi, toda la GPU) y RAM disponible mínima."""

    def __init__(self):
        super().__init__(daemon=True)
        self.vram = 0
        self.ram_min = 1e9
        self.stop = False

    def run(self):
        while not self.stop:
            try:
                v = subprocess.run(["nvidia-smi", "--id=0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True, timeout=5).stdout.strip()
                self.vram = max(self.vram, int(v))
                for line in open("/proc/meminfo"):
                    if line.startswith("MemAvailable"):
                        self.ram_min = min(self.ram_min, int(line.split()[1]) // 1024)
            except Exception:
                pass
            time.sleep(0.5)


def run(spec):
    name, _, sd = spec.partition("@")
    seed = int(sd) if sd else 42
    c = CASES[name]
    tag = name + (f"_s{seed}" if sd else "")
    mon = Monitor()
    mon.start()
    t0 = time.time()
    pid = http("/prompt", {"prompt": workflow(tag, c, seed)})["prompt_id"]
    while True:
        time.sleep(1)
        hist = http(f"/history/{pid}")
        if pid in hist:
            break
    secs = round(time.time() - t0, 1)
    mon.stop = True
    st = hist[pid].get("status", {})
    meta = dict(name=tag, modelo="MiniMax-H3-Image int8-convrot (Comfy-Org) + TE int8-convrot", prompt=c["prompt"],
                images=c.get("images", []), w=c["size"][0], h=c["size"][1], seed=seed, steps=6,
                segundos_total=secs, vram_pico_mib=mon.vram, ram_libre_min_mib=mon.ram_min,
                estado=st.get("status_str"), mensajes=[m[0] for m in st.get("messages", [])])
    outs = [im for o in hist[pid].get("outputs", {}).values() for im in o.get("images", [])]
    if outs:
        src = os.path.join(OUT, outs[0].get("subfolder", ""), outs[0]["filename"])
        shutil.move(src, os.path.join(OUT, f"C_h3_{tag}.png"))
    else:
        meta["error"] = [m for m in st.get("messages", []) if m[0] == "execution_error"]
    json.dump(meta, open(os.path.join(OUT, f"C_h3_{tag}.json"), "w"), ensure_ascii=False, indent=1)
    print(f"{tag}: {secs}s  VRAM pico {mon.vram} MiB  RAM libre min {mon.ram_min} MiB  {meta['estado']}", flush=True)


if __name__ == "__main__":
    for n in sys.argv[1:] or [k for k in CASES if k != "G1_taza_16mp"]:
        run(n)
