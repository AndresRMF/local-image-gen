"""Prompt rewriter: a vision LLM turns a short user request (any language) into the precise English
instruction an image model needs.

Why: MiniMax-H3-Image follows the text literally. "remove the flowers" also removed the door next to them;
"keep X, Y, Z exactly as they are; only change W" works. Users don't write like that, so an LLM that SEES
the reference pictures writes it for them. The model decides (EDIT vs CREATE, what to keep); the code only
validates the format and falls back to the user's text if the answer is malformed.

Works with any OpenAI-compatible endpoint that accepts images (tested with Gemma 4 12B on llama.cpp):

    from prompt_rewriter import rewrite, expand, translate
    text, ok, why, mode = rewrite("quítale las flores a la ventana", ["photo.jpg"])
    text, ok, why = expand("un gato astronauta en Marte, estilo acuarela")

CLI:  python prompt_rewriter.py rewrite "instruction" ref1.jpg [ref2.jpg ...]
      python prompt_rewriter.py expand  "idea"
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
import sys
import urllib.request

LLM_URL = os.environ.get("REWRITER_LLM_URL", "http://localhost:1234/v1/chat/completions")
LLM_MODEL = os.environ.get("REWRITER_LLM_MODEL", "local")

REWRITE_PROMPT = """You prepare instructions for MiniMax-H3, an image model that receives reference pictures \
and one English instruction. It follows the text literally: whatever the instruction does not protect, it may \
change or drop. Your job is to turn the user's request into one precise English instruction.

You see the reference picture(s) in order: the first is <Picture 1>{more}.
{extra}
User's request (it may be in Spanish): «{texto}»

First decide, from the user's words and the pictures, what kind of request it is:
- EDIT: one existing picture must stay as it is, with specific changes (add, remove or replace something, change \
light, weather, text, clothes...). Other pictures, if any, only supply elements to bring into it. The base is \
usually <Picture 1>, but follow the user's words.
- CREATE: the pictures are references for a mostly NEW image: recreate a meme, drawing, poster or scene with other \
people or objects, put people from photos into a new setting or style, combine references freely. No picture is \
kept as it is.

Then write the instruction as one paragraph of plain text:
- EDIT: start with "Keep everything in <Picture k> exactly as it is:" (k = the base) and list the concrete visible \
elements that must stay unchanged (people and their faces, objects, any text or signs, background, lighting, \
framing). Then "Only change:" followed by exactly what the user asked, nothing more, identifying each target by how \
it looks. Then one short sentence describing the final image.
- CREATE: describe the final image as a whole: medium and style, layout and framing, and every person or object in \
it. For each one say which picture it comes from and what to take from it (for example "the man on the left has the \
face, hair and build of the man in <Picture 2>", "drawn in the same flat cartoon style as <Picture 1>", "same layout, \
poses and expressions as <Picture 1>"). Whatever the user asks to invent, describe it concretely. Do not ask to \
keep any picture unchanged.
{multi}Rules: never add changes the user did not ask for. Quote text that is in a picture only if you can read it \
with certainty; otherwise just say "the text on the sign". Text the user asks to add or replace goes verbatim, \
inside quotes. Refer to pictures only as <Picture 1>, <Picture 2>, ...

Output exactly two lines and nothing else: the first is "MODE: EDIT" or "MODE: CREATE"; the second is the \
instruction. No preamble, no markdown, no quotes around it."""
REWRITE_MULTI = ("Mention every reference picture at least once and say what is taken from it.\n")
REWRITE_MASK = ("After the references you get ONE MORE picture that is not a reference: a copy of <Picture 1> where "
                "the user painted in translucent red the area to change. This is an EDIT of <Picture 1>, and the "
                "change happens only inside that area. Identify the area by what <Picture 1> shows there (for "
                "example \"the empty chair at the bottom right\"); never mention red paint or a mask.\n")
REWRITE_MARKS = ("After the references you get ONE MORE picture that is not a reference: a copy of <Picture 1> with "
                 "the user's marks drawn on top in a bright colour (boxes, circles, arrows, scribbles and short "
                 "handwritten notes). Read the marks as part of the request: each one points at a place, and its "
                 "note (if any) says what to do there. The notes are the user's own words, usually in Spanish: "
                 "understand them in the context of the picture and of the request, then write what to do there "
                 "as a plain change. Name each place by what <Picture 1> shows there (for example \"the empty "
                 "floor at the right of the window\"). Never mention or quote the marks, notes, boxes or arrows: "
                 "they are not part of the image and must not appear in it.\n")
EXPAND_PROMPT = """You write prompts for a text-to-image model that works best with a detailed English \
description of the whole image. Turn the user's idea (it may be in Spanish) into that description.

User's idea: «{texto}»

Write one paragraph of 60 to 180 words in English: the main subject and what it is doing, the setting, \
the composition and framing, the lighting and time of day, the colors and mood, and the medium (for a photo: \
camera, lens, depth of field; otherwise the art style). Keep every specific detail the user gave and do not \
contradict it; fill in only what they left open, in the spirit of their idea. Text that must appear in the \
image goes verbatim inside double quotes. Output only the description, with no preamble, no markdown and no \
quotes around it."""
TRANSLATE_PROMPT = """Translate this short instruction for an image model into concise English. Keep its \
meaning exactly; keep any text in quotes verbatim. If it is already English, return it unchanged. Output only \
the translation, with no preamble and no quotes around it.

«{texto}»"""


def _data_url(img, side: int = 896) -> str:
    """JPEG thumbnail as a data URL (path, data URL or PIL image)."""
    from PIL import Image
    if isinstance(img, str) and img.startswith("data:"):
        img = Image.open(io.BytesIO(base64.b64decode(img.split(",", 1)[1])))
    elif isinstance(img, str):
        img = Image.open(img)
    img = img.convert("RGB")
    img.thumbnail((side, side))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _overlay(src: str, mask: str, side: int = 896) -> str:
    """Picture 1 with the masked area painted translucent red, so the LLM sees where the change goes."""
    from PIL import Image
    im = Image.open(src).convert("RGB")
    im.thumbnail((side, side))
    m = Image.open(mask).convert("L").resize(im.size)
    red = Image.new("RGB", im.size, (255, 30, 30))
    return _data_url(Image.composite(Image.blend(im, red, 0.55), im, m.point(lambda v: 255 if v > 127 else 0)))


def _llm(content: list, max_tokens: int = 500) -> str:
    body = json.dumps({"model": LLM_MODEL, "temperature": 0.2, "stream": False, "max_tokens": max_tokens,
                       "messages": [{"role": "user", "content": content}]}).encode()
    req = urllib.request.Request(LLM_URL, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)["choices"][0]["message"].get("content") or ""


def _clean(out: str) -> str:
    out = out.strip().strip("`").strip()
    if out[:1] in "\"'«" and out[-1:] in "\"'»":
        out = out[1:-1].strip()
    return out


def rewrite(text: str, images: list[str], mask: str | None = None,
            marks: str | None = None) -> tuple[str, bool, str, str | None]:
    """Edit/compose with references -> (prompt, rewritten, reason_if_not, "edit"|"create"|None).
    `mask`: black/white image of the area to change. `marks`: Picture 1 with the user's drawn boxes/arrows/notes."""
    n = len(images)
    more = "".join(f", the next is <Picture {i}>" for i in range(2, n + 1))
    extra = REWRITE_MASK if mask else REWRITE_MARKS if marks else ""
    # str.replace, not format(): the user's text may contain braces
    prompt = (REWRITE_PROMPT.replace("{more}", more).replace("{multi}", REWRITE_MULTI if n > 1 else "")
              .replace("{extra}", extra).replace("{texto}", text.replace("»", "\"")))
    try:
        content = [{"type": "text", "text": prompt}]
        content += [{"type": "image_url", "image_url": {"url": _data_url(s)}} for s in images]
        if mask:
            content.append({"type": "image_url", "image_url": {"url": _overlay(images[0], mask)}})
        elif marks:
            content.append({"type": "image_url", "image_url": {"url": _data_url(marks)}})
        out = _llm(content, max_tokens=700)
    except Exception as e:
        return text, False, f"LLM did not answer: {type(e).__name__}: {e}", None
    out = _clean(out)
    mode = None
    m = re.match(r"\s*\**\s*MODE\s*:\s*(EDIT|CREATE)\b\**\s*", out, re.I)
    if m:
        mode, out = m.group(1).lower(), out[m.end():].strip()
    if not (40 <= len(out) <= 3000):
        return text, False, f"answer has an invalid length ({len(out)})", mode
    named = {int(k) for k in re.findall(r"<Picture (\d+)>", out)}
    if not named:
        return text, False, "answer names no picture", mode
    if any(k < 1 or k > n for k in named):
        return text, False, "answer names a picture that does not exist", mode
    if (mask or marks) and 1 not in named:
        return text, False, "answer does not name <Picture 1>", mode
    return out, True, "", mode


def expand(text: str) -> tuple[str, bool, str]:
    """Text-to-image: short idea (any language) -> detailed English description."""
    try:
        out = _clean(_llm([{"type": "text", "text": EXPAND_PROMPT.replace("{texto}", text.replace("»", "\""))}], 600))
    except Exception as e:
        return text, False, f"LLM did not answer: {type(e).__name__}: {e}"
    if not (60 <= len(out) <= 3000):
        return text, False, f"answer has an invalid length ({len(out)})"
    if "<Picture" in out:
        return text, False, "answer names pictures in a generation without references"
    return out, True, ""


def translate(text: str) -> tuple[str, bool, str]:
    """Short task text (e.g. for a LoRA task) -> concise English, nothing added."""
    try:
        out = _clean(_llm([{"type": "text", "text": TRANSLATE_PROMPT.replace("{texto}", text.replace("»", "\""))}], 200))
    except Exception as e:
        return text, False, f"LLM did not answer: {type(e).__name__}: {e}"
    if not out or len(out) > max(400, 4 * len(text)) or "\n\n" in out:
        return text, False, "invalid translation"
    return out, True, ""


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in ("rewrite", "expand", "translate"):
        sys.exit(__doc__)
    cmd, text, refs = sys.argv[1], sys.argv[2], sys.argv[3:]
    res = rewrite(text, refs) if cmd == "rewrite" else expand(text) if cmd == "expand" else translate(text)
    print(json.dumps(res, ensure_ascii=False, indent=1))
