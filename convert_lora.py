"""Normaliza LoRAs de Qwen-Image-2.1 al formato de diffusers (QwenImage21Transformer2DModel).

Las de ai-toolkit/ComfyUI traen `diffusion_model.*` y la MLP fusionada `img_mlp.gate_up`; este
diffusers usa `gate_layer` + `proj` y, sin convertir, DESCARTA EN SILENCIO esos tensores (la LoRA
queda a medias). Igual que la conversión del modelo base en diffusers
(single_file_utils.convert_qwen_image21_transformer_checkpoint_to_diffusers: «gate rows first»):
  gate_up.lora_B (2H, r) → gate_layer.lora_B = primera mitad, proj.lora_B = segunda mitad
  gate_up.lora_A (r, D)  → se comparte tal cual (misma entrada para las dos)
Exacto: B_gate·A y B_up·A son justo las dos mitades de B·A.
Las de PEFT (`transformer_blocks.*.lora_A.default.weight`) sólo cambian de nombre.

Uso: convert_lora.py entrada.safetensors salida.safetensors
"""
import sys

import torch
from safetensors.torch import load_file, save_file


def convertir(sd: dict) -> dict:
    out = {}
    for k, v in sd.items():
        k2 = k.replace(".default.", ".")
        for pre in ("diffusion_model.", "transformer."):
            if k2.startswith(pre):
                k2 = k2[len(pre):]
        if ".alpha" in k2:
            raise SystemExit(f"trae alpha ({k}); revisar la escala antes de convertir")
        if ".img_mlp.gate_up." in k2:
            if ".lora_B." in k2:
                gate, up = v.chunk(2, dim=0)
                out["transformer." + k2.replace("gate_up", "gate_layer")] = gate.contiguous()
                out["transformer." + k2.replace("gate_up", "proj")] = up.contiguous()
            else:
                out["transformer." + k2.replace("gate_up", "gate_layer")] = v
                out["transformer." + k2.replace("gate_up", "proj")] = v.clone()
            continue
        out["transformer." + k2] = v
    return out


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    sd = load_file(src)
    out = convertir(sd)
    # prueba de exactitud en el primer bloque fusionado
    for k in sd:
        if ".img_mlp.gate_up.lora_B." in k:
            ka = k.replace("lora_B", "lora_A")
            full = sd[k].float() @ sd[ka].float()
            base = "transformer." + k.replace(".default.", ".").split("diffusion_model.")[-1]
            g = out[base.replace("gate_up", "gate_layer")].float() @ out[base.replace("gate_up", "gate_layer").replace("lora_B", "lora_A")].float()
            u = out[base.replace("gate_up", "proj")].float() @ out[base.replace("gate_up", "proj").replace("lora_B", "lora_A")].float()
            assert torch.equal(torch.cat([g, u]), full), "la conversión no es exacta"
            break
    save_file(out, dst)
    print(f"{src}: {len(sd)} → {len(out)} tensores")
