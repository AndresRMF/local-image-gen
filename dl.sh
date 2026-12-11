set -e
cd ~/ImageGen/models
dl() { curl -fL --retry 20 --retry-delay 5 -C - -s -o "$2" "$1"; echo "OK $2 $(du -h "$2" | cut -f1)"; }
dl https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/resolve/main/vae/diffusion_pytorch_model.safetensors turbo/vae/diffusion_pytorch_model.safetensors &
dl https://huggingface.co/abenzerps/Qwen-Image-2.1-Turbo-Quantized/resolve/main/qwen-image-2.1-turbo-Q8_0.gguf qwen-image-2.1-turbo-Q8_0.gguf &
dl https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/resolve/main/text_encoder/model.safetensors turbo/text_encoder/model.safetensors &
wait
echo ALLDONE
