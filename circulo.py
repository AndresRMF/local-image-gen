"""Dibuja un círculo rojo sobre una imagen (la forma de «editar sólo aquí» que entiende Qwen-Image 2.1).
Uso: circulo.py entrada.png salida.png cx cy r   (fracciones 0-1 del ancho/alto; r del lado corto)"""
import sys

from PIL import Image, ImageDraw

src, dst, cx, cy, r = sys.argv[1], sys.argv[2], *map(float, sys.argv[3:6])
im = Image.open(src).convert("RGB")
w, h = im.size
R = r * min(w, h)
ImageDraw.Draw(im).ellipse([cx * w - R, cy * h - R, cx * w + R, cy * h + R], outline=(255, 0, 0), width=max(6, w // 150))
im.save(dst)
