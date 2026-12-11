"""Servidor local de imágenes para Image Studio: Qwen-Image-2.1 + MiniMax-H3-Image (2026-11-10/11).

Un proceso propio (lo arranca y lo apaga `imagegen_router.py` de la plataforma con
`start_new_session`); NUNCA corre dentro de uvicorn. Vive en la GPU 0 (la de pruebas
de pruebas; producción está entera en la 1) — `IMAGEGEN_GPU` la cambia.

    .venv/bin/python -I server.py --port 8774 --out out/generadas

DOS MOTORES, uno solo en la GPU a la vez (cada tarea dice cuál usa; el pedido puede forzar
`engine`):
- **minimax** (generar, editar, componer, traducir): MiniMax-H3-Image int8-convrot de Comfy-Org
  corriendo en un ComfyUI HIJO (127.0.0.1:8189, venv `.venv-comfy`, kernels Triton), en el
  MISMO grupo de procesos que este servidor → el killpg del router lo apaga también. ~4 MP,
  6 pasos: generar ~30 s, editar ~40 s con todo incluido. Llena la GPU (dynamic VRAM) mientras
  trabaja; antes de un pedido de Qwen se le pide `/free` (vuelve a ~0,5 GB sin cerrarse).
- **qwen** (las tareas con LoRA, mover, sin_fondo): Qwen-Image-2.1 base BF16 en este proceso,
  cargado A PEDIDO y liberado del todo antes de un pedido de MiniMax.

Memoria de Qwen (opción A): el DiT BF16 (15,5 GB) queda residente; el
codificador Qwen3-VL-8B (17,5 GB, pico ~20 GB) NO cabe a su lado en 32 GB, así que
por cada tanda de pedidos: DiT → RAM, se carga el codificador, codifica TODOS los
pedidos en cola, se libera, DiT → GPU y se generan uno a uno.

Reglas medidas (medidas propias):
- editar a ~1,3 MP (1152²): a ~1 MP una referencia GENERADA por el propio Qwen sale
  casi copiada con look HDR. Generar desde cero a ~1 MP va bien.
- VAE en BF16 (F32 + DiT BF16 no caben en el decode); tiling del VAE desde ~2,5 MP.
- `fast_patch_embed` NO: cambia los embeddings un 27 %.
- LoRAs de ComfyUI convertidas con convert_lora.py (loras/diffusers, 224 capas c/u).

MiniMax (medido 2026-11-11):
- obedece el texto al pie de la letra: con prompt corto «quita las flores» borró también la
  puerta; con «conserva X, Y, Z; cambia solo W» sale bien. `prompt_rewriter.py` (un LLM con visión) reescribe la
  instrucción con Gemma antes de llegar aquí (campo `texto_usuario` = lo que escribió el usuario).
- las referencias se nombran <Picture 1>, <Picture 2>…; h3_prompt() lo asegura si el texto
  dice «image 1» o no las nombra.
- área mínima 4 MP: un tamaño menor se genera a 4 MP con la misma proporción y se reduce.

API (sólo biblioteca estándar; escucha en 127.0.0.1):
    GET  /v1/health          200 {"state": ...} (los modelos cargan a pedido)
    GET  /v1/tasks           la tabla de tareas (para la interfaz)
    POST /v1/jobs            {task?, prompt, images?: [ruta absoluta | data:base64], w?, h?,
                              mp?, seed?, steps?, cfg?, neg?, lora?, lora_scale?, engine?,
                              texto_usuario?, reescrito?} → {"id"}
    GET  /v1/engines         qué motor está cargado, GPU 0 libre, si hay trabajo en curso
    POST /v1/engines/{qwen|minimax}/{load|unload}   a mano; 409 si no cabe (otro programa usa la
                             GPU 0: no se fuerza) o si hay un pedido en curso
    GET  /v1/jobs            lista (más recientes primero)
    GET  /v1/jobs/{id}       {state, step, steps, position, result?, error?}
    POST /v1/jobs/{id}/cancel
"""
from __future__ import annotations

import argparse
import base64
import gc
import io
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("IMAGEGEN_GPU", "0")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, "models/base")
LORAS = os.path.join(HERE, "loras/diffusers")
MP = 1024 * 1024

# ---- tareas: lo que la interfaz ofrece. {texto} = lo que escribe el usuario ---------------
TASKS = {
    "generar": {"label": "Generar", "refs": 0, "mp": 1.0, "engine": "minimax",
                "prompt": "{texto}", "hint": "Describa la imagen"},
    "editar": {"label": "Editar", "refs": 1, "mp": 1.3, "engine": "minimax",
               "prompt": "{texto}", "hint": "Qué cambiar. Un círculo rojo marca la zona a editar"},
    "componer": {"label": "Componer (varias referencias)", "refs": 10, "mp": 1.3, "engine": "minimax",
                 "prompt": "{texto}", "hint": "Ej.: pon a la persona de la imagen 1 frente a la puerta de la imagen 2"},
    "quitar": {"label": "Quitar objeto", "engine": "qwen", "refs": 1, "mp": 1.3, "lora": "object_remover",
               "prompt": "Remove the red highlighted object from the scene",
               "hint": "Marque el objeto con una caja roja", "mark": "box", "color": [239, 68, 68]},
    "garabato": {"label": "Garabato → objeto", "engine": "qwen", "refs": 1, "mp": 1.3, "lora": "doodle_in",
                 "prompt": "<doodle> Turn the magenta scribble into {texto}.",
                 "hint": "Garabato magenta donde va; escriba qué es (en inglés)", "mark": "scribble",
                 "color": [255, 0, 255]},
    "mover": {"label": "Mover objeto", "engine": "qwen", "refs": 1, "mp": 1.3,
              "prompt": "Move the object in the red box to the location of the green box. "
                        "Remove both boxes and keep everything else exactly the same.",
              "hint": "Caja roja = qué, caja verde = adónde", "mark": "box2"},
    "expandir": {"label": "Expandir (outpaint)", "engine": "qwen", "refs": 1, "mp": 1.3, "lora": "outpaint",
                 "prompt": "Outpaint the image: replace the solid gray areas with a seamless continuation "
                           "of the scene, keeping the existing picture unchanged.",
                 "hint": "El editor rellena con gris #808080 lo que se agrega", "pad": [128, 128, 128]},
    "restaurar": {"label": "Restaurar foto", "engine": "qwen", "refs": 1, "mp": 1.3, "lora": "restore",
                  "prompt": "Restore the photo: remove blur, noise and compression artifacts and recover "
                            "sharp, natural detail, keeping the same composition, people and colors.",
                  "hint": "Con fotos muy dañadas puede inventar rasgos de la cara"},
    "exposicion": {"label": "Corregir exposición", "engine": "qwen", "refs": 1, "mp": 1.3, "lora": "natural_exposure",
                   "prompt": "Transform the image with balanced neutral exposure"},
    "prenda": {"label": "Cambiar prenda", "engine": "qwen", "refs": 2, "mp": 1.3, "lora": "outfit_swap",
               "prompt": "Dress the person in image 1 in the {texto} shown in image 2. Keep their face, "
                         "hair, hands, pose and the background exactly the same.",
               "hint": "Imagen 1 = persona, imagen 2 = prenda; escriba la prenda (en inglés)"},
    "angulo": {"label": "Otro ángulo", "engine": "qwen", "refs": 1, "mp": 1.3, "lora": "multiple_angles",
               "prompt": "<mva> {texto}", "hint": "Ej.: right side view, eye-level shot. Cambia el fondo"},
    "traducir": {"label": "Traducir texto", "refs": 1, "mp": 1.3, "engine": "minimax",
                 "prompt": "Replace the text exactly as follows, keeping each line's font style, colour, "
                           "size and position: {texto}. Keep everything else exactly the same.",
                 "hint": "\"texto original\" -> \"traducción\"; …"},
    "sin_fondo": {"label": "Recortar sin fondo", "engine": "qwen", "refs": 1, "mp": 1.3,
                  "prompt": "Extract the {texto} from the image onto a transparent background. This is an "
                            "RGBA image with transparency; the background is fully transparent.",
                  "hint": "Qué recortar (en inglés)"},
    "consistente": {"label": "Editar sin mover el encuadre", "engine": "qwen", "refs": 1, "mp": 1.3, "lora": "consistency",
                    "prompt": "{texto}", "hint": "Como Editar, pero nada se desplaza"},
}

ENGINES = ("minimax", "qwen")
STEPS = 40
TILING_MP = 2.5            # desde aquí el decode del VAE va por partes
# ---- MiniMax (ComfyUI hijo) ----
COMFY_DIR = os.path.join(HERE, "ComfyUI")
COMFY_PY = os.path.join(HERE, ".venv-comfy/bin/python")
MM_DIR = os.path.join(HERE, "minimax")
COMFY_PORT = int(os.environ.get("IMAGEGEN_COMFY_PORT", "8189"))  # 8188 queda para pruebas a mano
COMFY_PID = os.path.join(MM_DIR, "comfy_srv.pid")
MM_IN = os.path.join(MM_DIR, "srv_in")      # referencias del pedido (temporales, se borran)
MM_OUT = os.path.join(MM_DIR, "srv_out")    # salida de ComfyUI antes de moverla a OUT
MM_DIT = "minimax_h3_image_pruned_int8_convrot.safetensors"
MM_TE = "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
MM_VAE = "minimax_h3_image_vae_fp16.safetensors"
MM_MODEL = "MiniMax-H3-Image int8-convrot (Comfy-Org) · TE Qwen3-VL-32B int8-convrot"
MM_STEPS = 6
MM_AREA = 2048 * 2048      # afinado para ~4 MP; menos se genera a 4 MP y se reduce
MM_MAX_SIDE = 6272
MM_NEED_MIB = 24_000       # con menos libre, dynamic VRAM tira de disco y se arrastra
MM_TIMEOUT_S = 900
NEED_TE_MIB = 21_000       # pico del codificador
NEED_DIT_MIB = 16_500      # DiT residente
EXTRA_PER_MP_MIB = 6_500   # activaciones de la generación por megapíxel (medido: 1,3 MP → +8,8 GB)
VRAM_WAIT_S = 600

STATE = {"state": "starting", "detail": "", "since": time.time()}
JOBS: dict[str, dict] = {}
ORDER: list[str] = []
COND = threading.Condition()
PIPE = None
DIT = None


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def set_state(s, detail=""):
    STATE.update(state=s, detail=detail, since=time.time())
    log(f"[{s}] {detail}")


# ---- VRAM ----------------------------------------------------------------------------
# La memoria se lee con nvidia-smi, NO con torch: torch.cuda.mem_get_info() abre un contexto de CUDA que deja
# ~300 MB de este proceso en la GPU 0 aunque Qwen nunca se cargue (la barra de estado pregunta cada 3 s).
GPU_ID = os.environ["CUDA_VISIBLE_DEVICES"]   # índice físico (CUDA_DEVICE_ORDER=PCI_BUS_ID, igual que nvidia-smi)
# Tras cada tanda de MiniMax se CIERRA ComfyUI (2026-11-11): la GPU 0 queda limpia y el
# siguiente pedido paga ~5 s de arranque (los pesos siguen en la caché de disco). IMAGEGEN_MM_KEEP=1 lo deja vivo.
MM_KEEP = os.environ.get("IMAGEGEN_MM_KEEP") == "1"


def _smi() -> tuple[int, int]:
    out = subprocess.run(["nvidia-smi", f"--id={GPU_ID}", "--query-gpu=memory.free,memory.total",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
    free, total = (int(x) for x in out.strip().split(","))
    return free, total


def torch_reserved_mib() -> int:
    """Lo que tiene torch en ESTE proceso (Qwen); 0 sin tocar CUDA si nunca se inicializó."""
    if "torch" not in sys.modules:
        return 0
    import torch
    return torch.cuda.memory_reserved() // 2**20 if torch.cuda.is_initialized() else 0


def free_mib() -> int:
    return _smi()[0]


def wait_vram(need: int, what: str, job: dict | None = None) -> None:
    """Espera (no falla) hasta que haya `need` MiB libres en NUESTRA GPU. Nunca mata
    procesos ajenos: si otra prueba ocupa la GPU 0, esperamos a que termine."""
    t0 = time.time()
    while True:
        f = free_mib()
        if f >= need:
            return
        msg = f"esperando VRAM para {what}: {f / 1024:.1f} GB libres de {need / 1024:.1f}"
        if STATE["detail"] != msg:
            set_state("waiting_vram", msg)
        if job is not None:
            job["detail"] = msg
        if time.time() - t0 > VRAM_WAIT_S:
            raise RuntimeError(f"sin VRAM tras {VRAM_WAIT_S // 60} min ({msg})")
        time.sleep(3)


# ---- Qwen (en este proceso, a pedido) --------------------------------------------------
def load_dit():
    global PIPE, DIT
    import torch
    from diffusers import QwenImage21Pipeline, QwenImage21Transformer2DModel
    if PIPE is not None:
        return
    COMFY.free()  # MiniMax suelta la GPU (sigue vivo)
    set_state("loading", "cargando Qwen (DiT BF16)")
    wait_vram(NEED_DIT_MIB, "el DiT de Qwen")
    t0 = time.time()
    PIPE = QwenImage21Pipeline.from_pretrained(BASE, transformer=None, text_encoder=None,
                                               dtype=torch.bfloat16)
    DIT = QwenImage21Transformer2DModel.from_pretrained(BASE, subfolder="transformer",
                                                       torch_dtype=torch.bfloat16).to("cuda")
    PIPE.transformer = DIT
    PIPE.vae.to("cuda")
    log(f"DiT listo en {time.time() - t0:.1f} s")
    set_state("ready")


def free_qwen():
    """Qwen fuera de la GPU (y de la RAM): MiniMax necesita la GPU entera. Recargarlo
    cuesta ~3–10 s desde la caché de páginas."""
    global PIPE, DIT
    if PIPE is None:
        return
    import torch
    PIPE = DIT = None
    gc.collect()
    torch.cuda.empty_cache()
    log("Qwen liberado de la GPU")


def park_dit():
    import torch
    if DIT.device.type == "cuda":
        t0 = time.time()
        DIT.to("cpu")
        torch.cuda.empty_cache()
        log(f"DiT → RAM en {time.time() - t0:.1f} s")


def unpark_dit(extra_mib: int):
    import torch
    if DIT.device.type != "cuda":
        wait_vram(NEED_DIT_MIB + extra_mib, "el DiT")
        t0 = time.time()
        DIT.to("cuda")
        log(f"DiT → GPU en {time.time() - t0:.1f} s")
    torch.cuda.empty_cache()


def encode_batch(jobs: list[dict]):
    """Carga el codificador, codifica los pedidos y lo libera (opción A)."""
    import torch
    from diffusers import QwenImage21Pipeline
    COMFY.free()
    if DIT is not None:
        park_dit()
    for j in jobs:
        j["detail"] = "cargando el codificador"
    wait_vram(NEED_TE_MIB, "el codificador", jobs[0])
    set_state("encoding", f"codificando {len(jobs)} pedido(s)")
    t0 = time.time()
    te_pipe = QwenImage21Pipeline.from_pretrained(BASE, transformer=None, vae=None,
                                                  dtype=torch.bfloat16, device_map="cuda")
    log(f"codificador cargado en {time.time() - t0:.1f} s")
    try:
        for j in jobs:
            if j.get("cancel"):
                continue
            j["state"], j["detail"] = "encoding", "leyendo el pedido"
            try:
                with torch.no_grad():
                    resized = [te_pipe.image_processor.resize(im, width=w, height=h)
                               for im, (w, h) in zip(j["_imgs"], j["_cond_sizes"])] or None
                    j["_enc"] = {p: te_pipe.encode_prompt(prompt=p, image=resized, device="cuda")
                                 for p in [j["prompt"]] + ([j["neg"]] if j["cfg"] > 1 else [])}
            except Exception as e:
                fail(j, e)
    finally:
        te_pipe.text_encoder = None
        del te_pipe
        gc.collect()
        torch.cuda.empty_cache()
        log(f"codificador liberado; tanda codificada en {time.time() - t0:.1f} s")


def generate(j: dict):
    import torch
    w, h = j["w"], j["h"]
    mp = w * h / MP
    if PIPE is None:
        load_dit()
    unpark_dit(int(EXTRA_PER_MP_MIB * mp))
    set_state("generating", j["id"])
    j["state"], j["detail"], j["started"] = "generating", "", time.time()
    enc = j.pop("_enc")
    PIPE.encode_prompt = lambda *a, **k: enc[k["prompt"]]

    def on_step(pipe, i, t, kw):
        j["step"] = i + 1
        if j.get("cancel"):
            pipe._interrupt = True
        return kw

    kw = {}
    if j["cfg"] > 1:
        kw.update(true_cfg_scale=j["cfg"], negative_prompt=j["neg"])
    lora = j.get("lora")
    if lora:
        PIPE.load_lora_weights(LORAS, weight_name=lora + ".safetensors", adapter_name=lora)
        PIPE.set_adapters([lora], adapter_weights=[j["lora_scale"]])
    if mp >= TILING_MP:
        PIPE.vae.enable_tiling()
    try:
        PIPE._interrupt = False
        with torch.no_grad():
            img = PIPE(prompt=j["prompt"], image=j["_imgs"] or None, width=w, height=h,
                       num_inference_steps=j["steps"], output_resolution=j["cond_res"],
                       generator=torch.Generator("cuda").manual_seed(j["seed"]),
                       callback_on_step_end=on_step, **kw).images[0]
    finally:
        PIPE._interrupt = False
        PIPE.vae.disable_tiling()
        if lora:
            PIPE.delete_adapters(lora)
        torch.cuda.empty_cache()
    if j.get("cancel"):
        j["state"], j["detail"] = "cancelled", ""
        return
    img = apply_mask(img, j)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    name = f"{stamp}_{j['task']}_{j['id'][:6]}"
    path = os.path.join(OUT, name + ".png")
    img.save(path)
    meta = {k: j.get(k) for k in ("id", "task", "engine", "texto", "texto_usuario", "reescrito", "prompt",
                                  "w", "h", "seed", "steps", "cfg", "neg", "lora", "lora_scale", "refs",
                                  "mascara", "mascara_aplicada", "marcas")}
    meta.update(model="Qwen-Image-2.1 base BF16", seconds=round(time.time() - j["started"], 1),
                created=stamp)
    with open(os.path.join(OUT, name + ".json"), "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    j.update(state="done", result=path, seconds=meta["seconds"], detail="")
    log(f"{j['id'][:6]} {j['task']} {w}x{h} en {meta['seconds']} s → {path}")


# ---- MiniMax (ComfyUI hijo) --------------------------------------------------------------
def _comfy_cmd() -> list[str]:
    return [COMFY_PY, "-s", "-E", "main.py", "--listen", "127.0.0.1", "--port", str(COMFY_PORT),
            "--disable-auto-launch", "--cache-none", "--fast-disk", "--disable-pinned-memory",
            "--enable-triton-backend",  # sin esto (torch cu128) cada paso tarda 3,8 s en vez de 1,1
            "--extra-model-paths-config", os.path.join(MM_DIR, "extra_model_paths.yaml"),
            "--input-directory", MM_IN, "--output-directory", MM_OUT,
            "--user-directory", os.path.join(MM_DIR, "comfy_user")]


class Comfy:
    """El ComfyUI de MiniMax. Lo lanzamos nosotros SIN sesión nueva: queda en nuestro grupo de
    procesos y el killpg del router (SIGTERM/SIGKILL) se lo lleva. Sólo tocamos el PID de nuestro
    pidfile verificado contra /proc/<pid>/cmdline — nunca por patrón ni por puerto."""

    def __init__(self):
        self.proc = None
        self.lock = threading.Lock()

    @property
    def url(self):
        return f"http://127.0.0.1:{COMFY_PORT}"

    def _req(self, path, body=None, timeout=10):
        import urllib.request
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.url + path, data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read() or b"null")

    def alive(self) -> bool:
        try:
            self._req("/system_stats", timeout=2)
            return True
        except Exception:
            return False

    @staticmethod
    def _pid_ours(pid: int) -> bool:
        try:
            cmd = open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\0", b" ").decode()
        except Exception:
            return False
        return "main.py" in cmd and f"--port {COMFY_PORT}" in cmd and MM_DIR in cmd

    def kill_stale(self):
        """Un ComfyUI de un servidor anterior que murió sin llevárselo (p. ej. kill -9 sólo al padre)."""
        try:
            pid = int(open(COMFY_PID).read().strip())
        except Exception:
            return
        if self._pid_ours(pid):
            log(f"ComfyUI viejo {pid} (de un servidor anterior): lo apago")
            os.kill(pid, 15)
            for _ in range(20):
                if not os.path.exists(f"/proc/{pid}"):
                    break
                time.sleep(0.5)
            else:
                os.kill(pid, 9)
        try:
            os.unlink(COMFY_PID)
        except FileNotFoundError:
            pass

    def ensure(self, job: dict | None = None):
        with self.lock:
            if self.proc is not None and self.proc.poll() is None and self.alive():
                return
            if self.proc is None or self.proc.poll() is not None:
                for d in (MM_IN, MM_OUT):
                    os.makedirs(d, exist_ok=True)
                env = dict(os.environ)
                env["VIRTUAL_ENV"] = os.path.join(HERE, ".venv-comfy")
                env["PATH"] = os.path.join(HERE, ".venv-comfy/bin") + ":" + env.get("PATH", "/usr/bin:/bin")
                logf = open(os.path.join(MM_DIR, "comfy_srv.log"), "w")
                set_state("loading", "arrancando ComfyUI (MiniMax)")
                if job is not None:
                    job["detail"] = "arrancando MiniMax"
                self.proc = subprocess.Popen(_comfy_cmd(), cwd=COMFY_DIR, env=env, stdout=logf,
                                             stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
                with open(COMFY_PID, "w") as f:
                    f.write(str(self.proc.pid))
            t0 = time.time()
            while time.time() - t0 < 180:
                if self.proc.poll() is not None:
                    raise RuntimeError(f"ComfyUI se cerró al arrancar (código {self.proc.returncode}; "
                                       f"ver {MM_DIR}/comfy_srv.log)")
                if self.alive():
                    log(f"ComfyUI listo en {time.time() - t0:.1f} s (pid {self.proc.pid})")
                    return
                time.sleep(1)
            raise RuntimeError("ComfyUI no respondió en 3 min")

    def reserved_mib(self) -> int:
        """VRAM que ocupa el proceso de ComfyUI según nvidia-smi. (Su `torch_vram_total` NO cuenta lo que
        dynamic VRAM tiene en la GPU: decía 32 MB con 8,7 GB puestos.)"""
        if self.proc is None or self.proc.poll() is not None:
            return 0
        try:
            out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=5).stdout
            return sum(int(m) for p, m in (l.split(",") for l in out.strip().splitlines() if l.strip())
                       if int(p) == self.proc.pid)
        except Exception:
            return 0

    def free(self):
        """MiniMax suelta la VRAM (los pesos vuelven a disco/caché); el proceso sigue vivo."""
        if self.proc is None or self.proc.poll() is not None:
            return
        try:
            self._req("/free", {"unload_models": True, "free_memory": True})
            time.sleep(1.5)
            log("MiniMax soltó la GPU")
        except Exception as e:
            log(f"/free de ComfyUI falló: {e}")

    def stop(self):
        if self.proc is not None and self.proc.poll() is None and self._pid_ours(self.proc.pid):
            self.proc.terminate()
            try:
                self.proc.wait(20)
            except Exception:
                self.proc.kill()
        try:
            os.unlink(COMFY_PID)
        except FileNotFoundError:
            pass


COMFY = Comfy()


def h3_prompt(prompt: str, nrefs: int) -> str:
    """MiniMax nombra las referencias <Picture n>. «image 2»/«imagen 2» → <Picture 2>; si el
    texto no nombra ninguna, la primera es la que se edita."""
    if not nrefs:
        return prompt
    p = re.sub(r"(?<!<)\b(?:the\s+)?(?:image|imagen|picture|foto)\s+(\d+)\b(?!>)", r"<Picture \1>", prompt,
               flags=re.I)
    if "<Picture" not in p:
        p = f"Edit <Picture 1>. {p}"
    return p


def h3_size(w: int, h: int) -> tuple[int, int]:
    """Lienzo de generación: ≥4 MP con la proporción pedida, lados múltiplos de 32."""
    import math
    s = max(1.0, math.sqrt(MM_AREA / (w * h)))
    gw, gh = w * s, h * s
    k = min(1.0, MM_MAX_SIDE / max(gw, gh))
    return max(32, round(gw * k / 32) * 32), max(32, round(gh * k / 32) * 32)


def h3_workflow(j: dict, ref_names: list[str]) -> dict:
    gw, gh = j["gen_w"], j["gen_h"]
    wf = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": MM_DIT, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": MM_TE, "type": "minimax", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": MM_VAE}},
        "5": {"class_type": "MiniMaxH3ImageConditioning",
              "inputs": {"clip": ["2", 0], "vae": ["3", 0], "prompt": j["prompt"], "width": gw, "height": gh}},
        "6": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["5", 0]}},
        "7": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "seed": j["seed"], "steps": MM_STEPS,
                                                   "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple",
                                                   "positive": ["5", 0], "negative": ["6", 0],
                                                   "latent_image": ["5", 1], "denoise": 1.0}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": j["id"]}},
    }
    for i, name in enumerate(ref_names, 1):
        wf[f"4{i:02d}"] = {"class_type": "LoadImage", "inputs": {"image": name}}
        wf["5"]["inputs"][f"images.image_{i}"] = [f"4{i:02d}", 0]
    return wf


def generate_minimax(j: dict):
    from PIL import Image
    free_qwen()
    COMFY.ensure(j)
    # lo que ComfyUI ya tiene reservado (pesos de un pedido anterior) también le sirve
    wait_vram(MM_NEED_MIB - COMFY.reserved_mib(), "MiniMax", j)
    set_state("generating", j["id"])
    j["state"], j["detail"], j["started"] = "generating", "MiniMax trabajando", time.time()
    ref_names, tmp = [], []
    try:
        for n, im in enumerate(j["_imgs"], 1):
            name = f"{j['id']}_{n}.png"
            path = os.path.join(MM_IN, name)
            (im.convert("RGB") if im.mode == "RGBA" else im).save(path)
            ref_names.append(name)
            tmp.append(path)
        pid = COMFY._req("/prompt", {"prompt": h3_workflow(j, ref_names)}, timeout=30)["prompt_id"]
        t0 = time.time()
        while True:
            if j.get("cancel"):
                try:
                    COMFY._req("/queue", {"delete": [pid]})
                    COMFY._req("/interrupt", {})
                except Exception:
                    pass
                j.update(state="cancelled", detail="")
                return
            if COMFY.proc.poll() is not None:
                raise RuntimeError(f"ComfyUI se cerró (código {COMFY.proc.returncode}; ver {MM_DIR}/comfy_srv.log)")
            hist = COMFY._req(f"/history/{pid}")
            if pid in (hist or {}):
                break
            if time.time() - t0 > MM_TIMEOUT_S:
                raise RuntimeError(f"MiniMax no terminó en {MM_TIMEOUT_S // 60} min")
            # 6 pasos de ~1,1 s tras ~15 s de codificar: una barra aproximada, no exacta
            j["step"] = min(MM_STEPS - 1, max(0, int((time.time() - t0 - 15) / 2)))
            time.sleep(1)
        st = hist[pid].get("status", {})
        outs = [im for o in hist[pid].get("outputs", {}).values() for im in o.get("images", [])]
        if st.get("status_str") != "success" or not outs:
            err = [m[1].get("exception_message", "") for m in st.get("messages", []) if m[0] == "execution_error"]
            raise RuntimeError("MiniMax falló: " + ("; ".join(err) or str(st.get("status_str"))))
        src = os.path.join(MM_OUT, outs[0].get("subfolder", ""), outs[0]["filename"])
        tmp.append(src)
        img = Image.open(src)
        img.load()
        if (img.width, img.height) != (j["w"], j["h"]):
            img = img.resize((j["w"], j["h"]), Image.LANCZOS)
        img = apply_mask(img, j)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        name = f"{stamp}_{j['task']}_{j['id'][:6]}"
        path = os.path.join(OUT, name + ".png")
        img.save(path)
    finally:
        for p in tmp:  # temporales que creamos nosotros en minimax/srv_in y srv_out
            try:
                os.unlink(p)
            except FileNotFoundError:
                pass
    j["step"] = MM_STEPS
    meta = {k: j.get(k) for k in ("id", "task", "engine", "texto", "texto_usuario", "reescrito",
                                  "reescritura_motivo", "prompt", "w", "h", "gen_w", "gen_h", "seed", "steps",
                                  "refs", "modo_gemma", "mascara", "mascara_aplicada", "marcas")}
    meta.update(model=MM_MODEL, seconds=round(time.time() - j["started"], 1), created=stamp)
    with open(os.path.join(OUT, name + ".json"), "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    j.update(state="done", result=path, seconds=meta["seconds"], detail="")
    log(f"{j['id'][:6]} {j['task']} MiniMax {j['gen_w']}x{j['gen_h']} en {meta['seconds']} s → {path}")


def fail(j, e):
    j.update(state="error", error=f"{type(e).__name__}: {e}", detail="")
    j.pop("_enc", None)
    log(f"{j['id'][:6]} falló: {j['error']}\n{traceback.format_exc()}")


GPU_LOCK = threading.Lock()  # un trabajo, una carga o una descarga a la vez sobre la GPU


def worker():
    """Un pedido (o una tanda de Qwen) a la vez. La tanda es el pedido más antiguo y los demás
    en cola del MISMO motor: cambiar de motor cuesta (liberar uno, cargar el otro)."""
    set_state("ready")
    while True:
        with COND:
            while not any(JOBS[i]["state"] == "queued" for i in ORDER):
                if STATE["state"] != "ready":
                    set_state("ready")
                COND.wait()
            queued = [JOBS[i] for i in ORDER if JOBS[i]["state"] == "queued"]
            engine = queued[0]["engine"]
            batch = [j for j in queued if j["engine"] == engine]
        with GPU_LOCK:
            run_batch(engine, batch)


def run_batch(engine: str, batch: list[dict]):
    if engine == "minimax":
        for j in batch:
            if j.get("cancel") or j["state"] != "queued":
                continue
            try:
                generate_minimax(j)
            except Exception as e:
                fail(j, e)
            finally:
                j.pop("_imgs", None)
                j.pop("_mask", None)
        with COND:
            more = any(JOBS[i]["state"] == "queued" and JOBS[i]["engine"] == "minimax" for i in ORDER)
        if not MM_KEEP and not more:
            COMFY.stop()
            log("MiniMax terminó: ComfyUI cerrado, la GPU 0 queda limpia")
        return
    try:
        encode_batch(batch)
    except Exception as e:
        for j in batch:
            if j["state"] in ("queued", "encoding"):
                fail(j, e)
        return
    for j in batch:
        if j["state"] == "encoding" and not j.get("cancel"):
            j["state"] = "encoded"
    for j in batch:
        if j.get("cancel") and j["state"] not in ("done", "error"):
            j.update(state="cancelled", detail="")
            j.pop("_enc", None)
            continue
        if j["state"] != "encoded":
            continue
        try:
            generate(j)
        except Exception as e:
            fail(j, e)
        finally:
            j.pop("_imgs", None)
            gc.collect()


# ---- motores: estado, cargar y descargar a mano (la interfaz) ---------------------------
def gpu_info() -> dict:
    free, total = _smi()
    return {"free_mib": free, "total_mib": total, "ours_mib": torch_reserved_mib()}


def engines_status() -> dict:
    g = gpu_info()
    alive = COMFY.proc is not None and COMFY.proc.poll() is None and COMFY.alive()
    mm_mib = COMFY.reserved_mib() if alive else 0
    qwen = "off"
    if PIPE is not None:
        qwen = "gpu" if DIT is not None and DIT.device.type == "cuda" else "ram"
    busy = GPU_LOCK.locked()
    running = next((JOBS[i] for i in reversed(ORDER) if JOBS[i]["state"] in ("encoding", "encoded", "generating")), None)
    return {"gpu": g, "busy": busy, "state": STATE["state"], "detail": STATE["detail"],
            "job": {"id": running["id"], "engine": running["engine"], "task": running["task"]} if running else None,
            "queued": sum(JOBS[i]["state"] == "queued" for i in ORDER),
            "qwen": {"state": qwen, "need_mib": NEED_DIT_MIB},
            # «warm» = ComfyUI corriendo con pesos en la GPU (≥1 GB); «up» = corriendo, pesos en disco/caché
            "minimax": {"state": ("warm" if mm_mib >= 1024 else "up") if alive else "off", "vram_mib": mm_mib,
                        "need_mib": MM_NEED_MIB}}


class NoRoom(Exception):
    pass


def check_room(name: str):
    """Antes de cargar: ¿cabe en la GPU 0 contando lo que NOSOTROS podemos soltar (el otro motor)?
    Si otro proceso la ocupa, NO se fuerza: se dice cuánto falta."""
    g = gpu_info()
    if name == "qwen":
        need, mine = NEED_DIT_MIB, (COMFY.reserved_mib() if COMFY.proc is not None and COMFY.proc.poll() is None else 0)
    else:
        need, mine = MM_NEED_MIB, torch_reserved_mib()
    room = g["free_mib"] + mine
    if room < need:
        raise NoRoom(f"La GPU 0 tiene {g['free_mib'] / 1024:.1f} GB libres (+{mine / 1024:.1f} GB que soltaría el otro "
                     f"motor) y {'Qwen' if name == 'qwen' else 'MiniMax'} necesita {need / 1024:.1f} GB. Otro programa "
                     "está usando la GPU 0; ciérrelo o espere a que termine.")


def mm_warmup():
    """Un pedido mínimo (256², sin guardar) para que codificador y DiT queden listos en la GPU."""
    wf = h3_workflow({"id": "warmup", "prompt": "a plain grey square", "seed": 1, "gen_w": 256, "gen_h": 256}, [])
    pid = COMFY._req("/prompt", {"prompt": wf}, timeout=30)["prompt_id"]
    t0 = time.time()
    while time.time() - t0 < 300:
        hist = COMFY._req(f"/history/{pid}")
        if pid in (hist or {}):
            for o in hist[pid].get("outputs", {}).values():
                for im in o.get("images", []):
                    try:
                        os.unlink(os.path.join(MM_OUT, im.get("subfolder", ""), im["filename"]))
                    except FileNotFoundError:
                        pass
            return
        time.sleep(1)
    raise RuntimeError("MiniMax no terminó de calentar en 5 min")


def engine_action(name: str, action: str) -> dict:
    if name not in ENGINES or action not in ("load", "unload"):
        raise ValueError("motor o acción desconocidos")
    if not GPU_LOCK.acquire(blocking=False):
        raise RuntimeError("Hay un pedido en curso; espere a que termine.")
    try:
        t0 = time.time()
        if action == "unload":
            if name == "qwen":
                free_qwen()
            else:
                COMFY.free()
                COMFY.stop()
                log("MiniMax apagado a mano")
        elif name == "qwen":
            check_room("qwen")
            load_dit()
        else:
            check_room("minimax")
            free_qwen()
            COMFY.ensure()
            set_state("loading", "calentando MiniMax")
            mm_warmup()
            log(f"MiniMax listo en {time.time() - t0:.1f} s")
        set_state("ready")
        return {"ok": True, "seconds": round(time.time() - t0, 1), **engines_status()}
    finally:
        GPU_LOCK.release()


# ---- pedidos ---------------------------------------------------------------------------
def dims(area_mp: float, ratio: float) -> tuple[int, int]:
    from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_dimensions
    w, h, _ = calculate_dimensions(area_mp * MP, ratio)
    return int(w), int(h)


def open_image(src: str):
    from PIL import Image
    if src.startswith("data:"):
        im = Image.open(io.BytesIO(base64.b64decode(src.split(",", 1)[1])))
    else:
        real = os.path.realpath(os.path.expanduser(src))
        if not any(real.startswith(r + os.sep) for r in ALLOWED_ROOTS):
            raise ValueError(f"ruta fuera de las carpetas permitidas: {src}")
        im = Image.open(real)
    im.load()
    return im.convert("RGBA") if im.mode != "RGBA" else im


def apply_mask(img, j: dict):
    """Zona pintada: del resultado se toma SÓLO lo pintado; fuera de ella queda el original (imagen 1).
    El borde se agranda un poco y se suaviza para que no se note la costura. Si el resultado no tiene la
    proporción de la imagen 1 no se puede calcar: se deja entero y se anota."""
    from PIL import Image, ImageFilter
    mask, base = j.get("_mask"), (j.get("_imgs") or [None])[0]
    if mask is None or base is None:
        return img
    if abs(img.width / img.height - base.width / base.height) > 0.02 * base.width / base.height:
        j["mascara_aplicada"] = False
        log(f"{j['id'][:6]} máscara no aplicada: proporción distinta ({img.width}x{img.height} vs {base.width}x{base.height})")
        return img
    r = max(2, round(max(img.size) * 0.006))
    m = mask.convert("L").resize(img.size, Image.BILINEAR).point(lambda v: 255 if v > 127 else 0)
    m = m.filter(ImageFilter.GaussianBlur(r)).point(lambda v: 255 if v > 16 else 0).filter(ImageFilter.GaussianBlur(r))
    base = base.convert("RGB").resize(img.size, Image.LANCZOS)
    j["mascara_aplicada"] = True
    return Image.composite(img.convert("RGB"), base, m)


def make_job(body: dict) -> dict:
    task = body.get("task") or ("editar" if body.get("images") else "generar")
    if task not in TASKS:
        raise ValueError(f"tarea desconocida: {task}")
    t = TASKS[task]
    engine = body.get("engine") or t.get("engine", "qwen")
    if engine not in ENGINES:
        raise ValueError(f"motor desconocido: {engine}")
    lora = body.get("lora", t.get("lora"))
    if engine == "minimax" and lora:
        raise ValueError(f"«{t['label']}» usa una LoRA de Qwen; MiniMax no la tiene")
    texto = (body.get("prompt") or "").strip()
    if "{texto}" in t["prompt"] and not texto:
        raise ValueError("falta el texto del pedido")
    prompt = t["prompt"].replace("{texto}", texto)
    srcs = list(body.get("images") or [])
    if len(srcs) > 10:
        raise ValueError("máximo 10 referencias")
    if t["refs"] and not srcs:
        raise ValueError(f"«{t['label']}» necesita una imagen de referencia")
    imgs = [open_image(s) for s in srcs]
    cond_res = int(body.get("cond_res") or 1024)
    cond_sizes = [dims(cond_res * cond_res / MP, im.width / im.height) for im in imgs]
    ratio = float(body.get("ratio") or (imgs[0].width / imgs[0].height if imgs else 1.0))
    extra = {}
    if engine == "minimax":
        prompt = h3_prompt(prompt, len(imgs))
        if body.get("w") and body.get("h"):
            w, h = int(body["w"]), int(body["h"])
        else:
            w, h = h3_size(ratio * 1000, 1000)
        if not (256 <= w <= MM_MAX_SIDE and 256 <= h <= MM_MAX_SIDE):
            raise ValueError(f"tamaño fuera de rango: {w}x{h}")
        gen_w, gen_h = h3_size(w, h)
        w, h = (w, h) if body.get("w") else (gen_w, gen_h)
        extra = {"gen_w": gen_w, "gen_h": gen_h}
    else:
        if body.get("w") and body.get("h"):
            w, h = int(body["w"]) // 16 * 16, int(body["h"]) // 16 * 16
        else:
            w, h = dims(float(body.get("mp") or t["mp"]), ratio)
        if not (256 <= w <= 3072 and 256 <= h <= 3072):
            raise ValueError(f"tamaño fuera de rango: {w}x{h}")
    cfg = float(body.get("cfg") or 1)
    if lora and not os.path.exists(os.path.join(LORAS, lora + ".safetensors")):
        raise ValueError(f"LoRA desconocida: {lora}")
    seed = body.get("seed")
    mask_src = body.get("mask")
    if mask_src and not imgs:
        raise ValueError("la zona pintada necesita la imagen 1")
    jid = uuid.uuid4().hex
    return {"id": jid, "task": task, "engine": engine, "texto": texto, "prompt": prompt,
            "texto_usuario": str(body.get("texto_usuario") or texto)[:4000],
            "reescrito": body.get("reescrito"), "reescritura_motivo": body.get("reescritura_motivo"), **extra,
            "refs": [s if not s.startswith("data:") else "(subida)" for s in srcs],
            "_imgs": imgs, "_cond_sizes": cond_sizes, "_mask": open_image(mask_src) if mask_src else None,
            "mascara": mask_src if mask_src and not mask_src.startswith("data:") else None,
            "marcas": body.get("marcas"), "modo_gemma": body.get("modo_gemma"), "cond_res": cond_res,
            "w": w, "h": h, "seed": int(seed) if seed not in (None, "") else random.randrange(2**31),
            "steps": MM_STEPS if engine == "minimax" else max(1, min(80, int(body.get("steps") or STEPS))),
            "cfg": cfg,
            "neg": body.get("neg") or " ", "lora": lora,
            "lora_scale": float(body.get("lora_scale") or 1.0),
            "state": "queued", "step": 0, "detail": "", "created": time.time()}


def public(j: dict) -> dict:
    d = {k: v for k, v in j.items() if not k.startswith("_")}
    if j["state"] == "queued":
        q = [i for i in ORDER if JOBS[i]["state"] in ("queued", "encoding", "encoded", "generating")]
        d["position"] = q.index(j["id"]) if j["id"] in q else 0
    return d


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        p = self.path.split("?")[0]
        if p == "/v1/health":
            ok = STATE["state"] not in ("starting", "loading", "error")
            return self._send(200 if ok else 503, {**STATE, "free_mib": free_mib() if PIPE else None,
                                                   "queued": sum(JOBS[i]["state"] == "queued" for i in ORDER)})
        if p == "/v1/engines":
            return self._send(200, engines_status())
        if p == "/v1/tasks":
            return self._send(200, TASKS)
        if p == "/v1/jobs":
            return self._send(200, [public(JOBS[i]) for i in reversed(ORDER[-50:])])
        m = re.fullmatch(r"/v1/jobs/([0-9a-f]{32})", p)
        if m and m[1] in JOBS:
            return self._send(200, public(JOBS[m[1]]))
        self._send(404, {"error": "no existe"})

    def do_POST(self):
        p = self.path.split("?")[0]
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if n > 200 * 2**20:
                return self._send(413, {"error": "pedido demasiado grande"})
            body = json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            return self._send(400, {"error": "JSON inválido"})
        if p == "/v1/jobs":
            if STATE["state"] == "error":
                return self._send(503, {"error": STATE["detail"]})
            try:
                j = make_job(body)
            except Exception as e:
                return self._send(400, {"error": str(e)})
            with COND:
                JOBS[j["id"]] = j
                ORDER.append(j["id"])
                COND.notify()
            return self._send(200, public(j))
        m = re.fullmatch(r"/v1/engines/(qwen|minimax)/(load|unload)", p)
        if m:
            try:
                return self._send(200, engine_action(m[1], m[2]))
            except NoRoom as e:
                return self._send(409, {"error": str(e), "no_room": True})
            except RuntimeError as e:
                return self._send(409, {"error": str(e)})
            except Exception as e:
                log(f"{m[2]} {m[1]} falló: {e}\n{traceback.format_exc()}")
                set_state("ready")
                return self._send(500, {"error": f"{type(e).__name__}: {e}"})
        m = re.fullmatch(r"/v1/jobs/([0-9a-f]{32})/cancel", p)
        if m and m[1] in JOBS:
            j = JOBS[m[1]]
            if j["state"] in ("queued", "encoding", "encoded", "generating"):
                j["cancel"] = True
                if j["state"] == "queued":
                    j.update(state="cancelled")
            return self._send(200, public(j))
        self._send(404, {"error": "no existe"})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8774)
    ap.add_argument("--out", default=os.path.join(HERE, "out/generadas"))
    ap.add_argument("--allow", action="append", default=[],
                    help="carpetas de las que se pueden leer referencias (además de --out)")
    a = ap.parse_args()
    OUT = os.path.realpath(os.path.expanduser(a.out))
    os.makedirs(OUT, exist_ok=True)
    ALLOWED_ROOTS = [OUT] + [os.path.realpath(os.path.expanduser(x)) for x in a.allow]
    COMFY.kill_stale()
    threading.Thread(target=worker, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    log(f"Qwen-Image-2.1 + MiniMax-H3-Image en 127.0.0.1:{a.port} · GPU {os.environ['CUDA_VISIBLE_DEVICES']} · salida {OUT}")
    srv.serve_forever()
