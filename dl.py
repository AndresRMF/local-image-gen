from huggingface_hub import snapshot_download, hf_hub_download
import os
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER","0")
# configs + processor + scheduler + TE + VAE of the official Turbo (skip the bf16 transformer shards)
snapshot_download("Qwen/Qwen-Image-2.1-Turbo", local_dir="models/turbo",
                  ignore_patterns=["transformer/diffusion_pytorch_model-*", "assets/*"])
hf_hub_download("abenzerps/Qwen-Image-2.1-Turbo-Quantized", "qwen-image-2.1-turbo-Q8_0.gguf", local_dir="models")
print("DONE")
