import os
import re
import json
import textwrap
import random
import time
import io
import sys
from typing import List, Dict, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageFilter

import pyttsx3
from openai import OpenAI, RateLimitError

from moviepy import (
    AudioFileClip,
    ColorClip,
    CompositeVideoClip,
    concatenate_videoclips,
    ImageClip,
)

# ===================== ✅ GEMINI (for images) ===================== #
# pip install -U google-genai
try:
    from google import genai
    from google.genai import types
except Exception:
    genai = None
    types = None
# ================================================================ #

# ----------------- SMALL .env LOADER (no extra lib) ----------------- #
def load_dotenv(path: str = ".env") -> None:
    """
    Allows you to create a .env file:
      GEMINI_API_KEY=YOUR_KEY
      OPENAI_API_KEY=YOUR_KEY
    so you don't need PowerShell / environment variables.
    """
    if not os.path.exists(path):
        return
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k and v and k not in os.environ:
                    os.environ[k] = v
    except Exception:
        pass

load_dotenv()

print("[DEBUG] Running script:", __file__)

# ----------------- OPENAI ----------------- #
client = OpenAI()  # reads OPENAI_API_KEY from env automatically

# ----------------- GEMINI KEY ----------------- #
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

# ----------------- FLAGS ----------------- #
ENABLE_AI_IMAGES = True
AI_IMAGES_PER_SCENE = 2               # EXACTLY 2 images per scene
OVERWRITE_EXISTING_IMAGES = True      # delete old scene images and replace

# If you set this to "AUTO", code will list/try models and pick a working one.
GEMINI_IMAGE_MODEL = "AUTO"

# Candidate model names to try (we try both with/without "models/" prefix)
GEMINI_IMAGE_MODEL_CANDIDATES = [
    "imagen-3.0-generate-002",
    "imagen-3.0-fast-generate-001",
    "imagen-2.0-generate-001",
    "gemini-1.5-flash-image-preview",
    "gemini-2.0-flash-image",
    "gemini-2.5-flash-image",
]

# ----------------- VIDEO LAYOUT ----------------- #
FRAME_W, FRAME_H = 1280, 720

TOP_H = int(FRAME_H * 0.25)
IMG_TOP = TOP_H
IMG_H = int(FRAME_H * 0.65)
BOTTOM_H = FRAME_H - (TOP_H + IMG_H)

TITLE_BG_RGBA = (10, 15, 35, 215)
TITLE_FONT_SIZE = 50
DEF_FONT_SIZE = 30

BLUR_RADIUS = 22
BLUR_DARKEN_ALPHA = 90


# ----------------- BASIC HELPERS ----------------- #
def _assets_dir() -> str:
    base = os.path.dirname(os.path.abspath(__file__))
    assets = os.path.join(base, "assets")
    os.makedirs(assets, exist_ok=True)
    return assets

def _norm(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def clean_script_text(script: str) -> str:
    cleaned_lines = []
    for line in script.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            s = s.lstrip("#").strip()
        if s.startswith(("-", "*")):
            s = s.lstrip("-*").strip()
        if s:
            cleaned_lines.append(s)
    return "\n".join(cleaned_lines)

def clean_script_for_tts(script: str) -> str:
    return re.sub(r"\#+\s*", "", script)

def detect_audience(raw: str) -> str:
    low = raw.lower()
    for kw in ["for kids", "for kid", "for children", "for child", "kids", "children", "10 year old", "10-year-old"]:
        if kw in low:
            return "kids"
    return "adult"


# ----------------- GPT: CORE TOPIC ----------------- #
def extract_core_topic_gpt(user_input: str) -> str:
    def is_sentence_like(t: str) -> bool:
        if not t:
            return True
        tt = t.strip()
        low = tt.lower()
        if len(tt.split()) > 12:
            return True
        if re.search(r"[.!?]\s*$", tt):
            return True
        if any(x in low for x in [
            "explain", "tell me", "describe", "write", "generate", "create",
            "i want", "please", "can you", "could you", "help me", "means",
            "for kids", "for children", "kids", "children"
        ]):
            return True
        if any(x in tt for x in [";", ":", " because ", " so ", " which ", " that "]):
            return True
        return False

    def parse_json(raw: str) -> str:
        s = raw.strip()
        if s.startswith("```"):
            s = re.sub(r"^```(?:json)?", "", s.strip(), flags=re.IGNORECASE).strip()
            s = re.sub(r"```$", "", s).strip()
        start = s.find("{")
        end = s.rfind("}")
        if start != -1 and end != -1 and start < end:
            s = s[start:end + 1]
        data = json.loads(s)
        return str(data.get("core_topic", "")).strip()

    prompt1 = f"""
Return ONLY valid JSON. No markdown. No extra text.

Extract ONLY the core topic (short noun phrase) from the user input.
User input may be messy or a paragraph.

RULES:
- 2 to 10 words (or short comma-separated list, max 8 items)
- NO instruction words (explain, tell me, describe, write, generate, create)
- NO audience words (for kids, kids, children)
- Not a sentence. No ending punctuation.

User input:
\"\"\"{user_input}\"\"\"

Return:
{{"core_topic":"..."}}
""".strip()

    try:
        r1 = client.responses.create(
            model="gpt-4o-mini",
            input=prompt1,
            max_output_tokens=80,
            temperature=0,
        )
        core = parse_json(r1.output[0].content[0].text)
        core = re.sub(r"\s+", " ", core).strip()

        if is_sentence_like(core):
            prompt2 = f"""
Return ONLY valid JSON. No markdown. No extra text.

Compress this into a SHORT TOPIC PHRASE (not a sentence).

STRICT:
- 2 to 8 words OR comma-separated list (max 6 items)
- Remove instruction/audience words
- No ending punctuation

Text:
\"\"\"{core}\"\"\"

Return:
{{"core_topic":"..."}}
""".strip()

            r2 = client.responses.create(
                model="gpt-4o-mini",
                input=prompt2,
                max_output_tokens=60,
                temperature=0,
            )
            core2 = parse_json(r2.output[0].content[0].text)
            core2 = re.sub(r"\s+", " ", core2).strip()

            if not is_sentence_like(core2) and core2:
                return core2.strip().strip(" .!?;:-,")

        if core and not is_sentence_like(core):
            return core.strip().strip(" .!?;:-,")

        return "the topic"

    except Exception as e:
        print("[WARN] Core topic extraction failed:", e)
        return "the topic"


# ----------------- GPT: CONCEPTS ----------------- #
def extract_concepts_and_definitions(core_topic: str, audience: str) -> Dict[str, str]:
    style = "a 10-year-old kid" if audience == "kids" else "an adult beginner"
    prompt = f"""
You are a friendly teacher explaining ideas to {style}.

Topic:
\"\"\"{core_topic}\"\"\"

TASK:
1) Pick 3–8 most important concepts.
2) For each concept, write ONE short definition.

RULES:
- Exactly 1 sentence per definition
- Max 120 characters
- No examples
- Return ONLY valid JSON (no markdown)

Return ONLY valid JSON:
[
  {{"name":"concept","definition":"short sentence"}},
  ...
]
""".strip()

    try:
        resp = client.responses.create(
            model="gpt-4o-mini",
            input=prompt,
            max_output_tokens=600,
            temperature=0,
        )
    except RateLimitError as e:
        print("[ERROR] Rate limit hit extracting concepts:", e)
        return {}

    raw = resp.output[0].content[0].text.strip()
    cleaned = raw
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?", "", cleaned.strip(), flags=re.IGNORECASE).strip()
        cleaned = re.sub(r"```$", "", cleaned).strip()
    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start != -1 and end != -1 and start < end:
        cleaned = cleaned[start:end + 1]

    concepts: Dict[str, str] = {}
    try:
        data = json.loads(cleaned)
        if isinstance(data, list):
            for item in data:
                if not isinstance(item, dict):
                    continue
                name = (item.get("name") or "").strip()
                definition = (item.get("definition") or "").strip()
                if not name or not definition:
                    continue
                definition = re.sub(r"\s+", " ", definition).strip()
                if len(definition) > 140:
                    definition = definition[:137] + "..."
                concepts[name.lower()] = definition
    except Exception as e:
        print("[WARN] Failed parsing concepts JSON:", e)
        print("[WARN] Raw:", raw)

    print("[INFO] Concepts + defs:", concepts)
    return concepts


def enforce_means_lines(script: str, concept_names: List[str]) -> str:
    if not script:
        return script
    lines = [l.strip() for l in script.splitlines() if l.strip()]
    if not concept_names:
        return "\n".join(lines)

    def is_means_for(line: str, concept: str) -> bool:
        low = line.lower()
        return low.startswith(concept.lower()) and (" means " in f" {low} ")

    seen = {c.lower(): False for c in concept_names}
    out = []
    for l in lines:
        removed = False
        for c in concept_names:
            if is_means_for(l, c):
                if seen[c.lower()]:
                    removed = True
                else:
                    seen[c.lower()] = True
                break
        if not removed:
            out.append(l)

    present = {c.lower(): False for c in concept_names}
    for l in out:
        for c in concept_names:
            if is_means_for(l, c):
                present[c.lower()] = True

    for c in concept_names:
        if not present[c.lower()]:
            out.append(f"{c} means a key idea explained simply in one sentence.")

    return "\n".join(out)


# ----------------- GPT: STORY SCRIPT ----------------- #
def generate_kid_friendly_script(core_topic: str, concept_names: List[str], audience: str) -> str:
    if not concept_names:
        concept_names = [core_topic]

    concept_list_str = "\n".join(f"- {c}" for c in concept_names)

    tone = (
        "very simple, cozy, playful, vivid, kid-friendly"
        if audience == "kids"
        else "cozy, engaging, vivid, simple everyday language"
    )

    seed = random.randint(1000, 9999)

    prompt = f"""
Write a CONNECTED STORY in natural PARAGRAPHS (like the Clara example style),
but DO NOT copy Clara or crafts. Make a fresh character, fresh cozy place, and fresh everyday problem.

TOPIC:
"{core_topic}"

TONE:
{tone}

CONCEPTS (use EXACT spelling and EXACT order; do not rename):
{concept_list_str}

THE FEEL:
- One main character + one cozy setting (stay consistent)
- Start with a real everyday problem connected to the topic
- Concepts show up naturally through objects/actions (show, don’t lecture)
- Focus more on the topic via story moments (not a lecture)
- Vivid details (props, small actions, moments)
- Feels like a mini animated episode

STRICT 'means' RULES:
- ONLY definition sentences may contain the word "means"
- For EACH concept (in order), include EXACTLY ONE definition sentence:
  <CONCEPT> means <definition>.
- <CONCEPT> must match EXACTLY from the list
- Each definition <= 140 characters
- No other sentence may contain "means"

OUTPUT:
- Natural paragraphs (NOT one sentence per line)
- No bullet points, no headings, no numbering
- Use this seed to vary character/setting/problem: {seed}

Now write the full story.
""".strip()

    resp = client.responses.create(
        model="gpt-4o-mini",
        input=prompt,
        max_output_tokens=900,
        temperature=0.85,
    )

    story = clean_script_text(resp.output[0].content[0].text).strip()
    story = enforce_means_lines(story, concept_names)
    return story


# ----------------- SCENES ----------------- #
def split_script_into_scenes(script: str) -> List[str]:
    txt = re.sub(r"\s+", " ", script).strip()
    if not txt:
        return []
    sents = re.split(r"(?<=[.!?])\s+", txt)
    return [s.strip() for s in sents if s and s.strip()]


# ----------------- TTS ----------------- #
def generate_tts_audio_per_scene(scenes: List[str], base_name: str = "scene_audio") -> List[str]:
    engine = pyttsx3.init()
    rate = engine.getProperty("rate")
    engine.setProperty("rate", int(rate * 0.9))

    audio_paths: List[str] = []
    for idx, sentence in enumerate(scenes, start=1):
        audio_path = f"{base_name}_{idx}.wav"
        audio_paths.append(audio_path)
        engine.save_to_file(sentence, audio_path)
        print(f"[TTS] Scene {idx}: {sentence}")
    engine.runAndWait()
    return audio_paths


# ----------------- ASSETS: MULTI IMAGE PER SCENE ----------------- #
def find_scene_images(scene_index: int) -> List[str]:
    base = _assets_dir()
    files = os.listdir(base)
    exts = ("png", "jpg", "jpeg")

    # Accept BOTH:
    #  scene1_1.png  / Scene1_1.png
    #  scene1.png    / Scene1.png
    prefix = f"scene{scene_index}_".lower()

    numbered: List[str] = []
    for name in files:
        low = name.lower()
        if low.startswith(prefix) and low.rsplit(".", 1)[-1] in exts:
            numbered.append(os.path.join(base, name))

    def _key(p: str):
        n = os.path.basename(p).lower()
        m = re.search(r"scene\d+_(\d+)\.", n)
        return int(m.group(1)) if m else 9999

    numbered.sort(key=_key)
    if numbered:
        print(f"[INFO] Using images for scene {scene_index}: {numbered}")
        return numbered

    for name in files:
        low = name.lower()
        for e in exts:
            if low == f"scene{scene_index}.{e}":
                p = os.path.join(base, name)
                print(f"[INFO] Using single image for scene {scene_index}: {p}")
                return [p]

    print(f"[INFO] No image found for scene {scene_index}")
    return []


# ===================== GEMINI IMAGE GENERATION ===================== #
def make_gemini_client() -> Optional["genai.Client"]:
    if genai is None:
        print("[GEMINI][WARN] google-genai not installed. Run: pip install -U google-genai")
        return None
    if not GEMINI_API_KEY:
        print("[GEMINI][WARN] GEMINI_API_KEY not found (env or .env).")
        return None
    try:
        return genai.Client(api_key=GEMINI_API_KEY)
    except Exception as e:
        print("[GEMINI][WARN] Failed creating Gemini client:", e)
        return None

gemini_client = make_gemini_client()

def list_gemini_models() -> List[str]:
    if gemini_client is None:
        return []
    try:
        # SDK returns an iterator of model objects
        models = gemini_client.models.list()
        names = []
        for m in models:
            name = getattr(m, "name", None) or str(m)
            names.append(name)
        return names
    except Exception as e:
        print("[GEMINI][WARN] Could not list models:", e)
        return []

def _delete_existing_scene_images(scene_index: int) -> None:
    base = _assets_dir()
    exts = ("png", "jpg", "jpeg")
    for fname in os.listdir(base):
        low = fname.lower()
        is_numbered = low.startswith(f"scene{scene_index}_")
        is_single = any(low == f"scene{scene_index}.{e}" for e in exts)
        if (is_numbered or is_single) and low.rsplit(".", 1)[-1] in exts:
            try:
                os.remove(os.path.join(base, fname))
            except Exception:
                pass

def _save_png_bytes(png_bytes: bytes, out_path: str) -> None:
    img = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    img.save(out_path, format="PNG")

def build_ai_image_prompt(topic_title: str, scene_text: str) -> str:
    st = re.sub(r"\s+", " ", scene_text).strip()
    is_def = " means " in f" {st.lower()} "

    style = (
        "High-quality animated cartoon frame, 2D animation look, clean line art, "
        "soft shading, vibrant colors, kid-friendly, expressive faces, "
        "clear composition, cinematic lighting, NOT photorealistic."
    )
    negatives = (
        "No text, no captions, no speech bubbles, no subtitles, no watermark, no logo, "
        "no letters, no words, no UI."
    )
    action = (
        "This is a concept explanation moment. Show a strong visual metaphor using objects and simple shapes."
        if is_def else
        "Show the action in the scene clearly like a frame from a kids animated show."
    )
    return f"{style}\nTopic: {topic_title}\nScene: {st}\n\n{action}\n\n{negatives}"

def _try_generate_with_model(model_name: str, prompt: str) -> Optional[bytes]:
    """
    Returns PNG bytes if success else None.
    Tries both "model" and "models/model" because Google SDK sometimes expects either.
    """
    if gemini_client is None or types is None:
        return None

    candidates = [model_name]
    if not model_name.startswith("models/"):
        candidates.append("models/" + model_name)

    for m in candidates:
        try:
            resp = gemini_client.models.generate_images(
                model=m,
                prompt=prompt,
                config=types.GenerateImagesConfig(
                    number_of_images=1,
                    aspect_ratio="1:1",
                ),
            )
            imgs = getattr(resp, "generated_images", None)
            if not imgs:
                return None
            gi0 = imgs[0]
            img_bytes = gi0.image.image_bytes if gi0 and gi0.image else None
            return img_bytes
        except Exception as e:
            # We only print short msg; main loop prints the 404 reason anyway
            last = str(e)
            if "404" in last or "NOT_FOUND" in last:
                continue
            # other errors (quota, permission) also bubble up
            continue

    return None

def choose_working_gemini_image_model() -> Optional[str]:
    """
    1) If user sets GEMINI_IMAGE_MODEL to something specific, try that first.
    2) Else try common candidates.
    3) If still none, return None.
    """
    if gemini_client is None:
        return None

    test_prompt = "A simple cute cartoon cat sitting on a chair, 2D animation style, no text."

    # user-specified
    if GEMINI_IMAGE_MODEL and GEMINI_IMAGE_MODEL != "AUTO":
        b = _try_generate_with_model(GEMINI_IMAGE_MODEL, test_prompt)
        if b:
            return GEMINI_IMAGE_MODEL

    # try candidates
    for cand in GEMINI_IMAGE_MODEL_CANDIDATES:
        b = _try_generate_with_model(cand, test_prompt)
        if b:
            return cand

    return None

def generate_ai_images_for_scenes(topic_title: str, scenes: List[str]) -> bool:
    """
    Returns True if Gemini actually generated images, else False.
    If Gemini not available, we do NOT crash; we just return False.
    """
    assets = _assets_dir()

    if gemini_client is None:
        print("[AI][WARN] Gemini not configured. Will use existing folder images / placeholders.")
        return False

    working_model = choose_working_gemini_image_model()
    if not working_model:
        print("\n[AI][ERROR] Your Gemini key/project does NOT have any image-generation model available.")
        print("[AI] Run: python kids_video_generator.py --list-models")
        print("[AI] Then enable image generation in Google AI Studio / billing, or use a project that has Imagen enabled.")
        print("[AI] Continuing WITHOUT Gemini images.\n")
        return False

    print(f"[AI] Using Gemini image model: {working_model}")
    print(f"[AI] Generating {AI_IMAGES_PER_SCENE} image(s)/scene into: {assets}")

    for idx, scene_text in enumerate(scenes, start=1):
        if OVERWRITE_EXISTING_IMAGES:
            _delete_existing_scene_images(idx)

        for k in range(1, AI_IMAGES_PER_SCENE + 1):
            out_path = os.path.join(assets, f"Scene{idx}_{k}.png")  # your naming style
            prompt = build_ai_image_prompt(topic_title, scene_text)

            ok = False
            for attempt in range(1, 4):
                print(f"[GEMINI] Scene {idx} img {k} (attempt {attempt}) -> {out_path}")
                img_bytes = _try_generate_with_model(working_model, prompt)
                if img_bytes:
                    _save_png_bytes(img_bytes, out_path)
                    print(f"[AI] Saved: {out_path}")
                    ok = True
                    break
                time.sleep(1.2 * attempt)

            if not ok:
                print(f"[AI][WARN] Failed Gemini image for Scene{idx}_{k}.png. Will fallback to folder/placeholder.")

    return True


# ----------------- RENDER: TOP BAR ----------------- #
def _load_font(path: str, size: int):
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        try:
            return ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", size)
        except Exception:
            return ImageFont.load_default()

def make_top_bar_clip(title_text: str, definition_text: str, duration: float) -> ImageClip:
    w, h = FRAME_W, TOP_H
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, w, h), fill=TITLE_BG_RGBA)

    title_font = _load_font(r"C:\Windows\Fonts\arialbd.ttf", TITLE_FONT_SIZE)
    def_font = _load_font(r"C:\Windows\Fonts\arial.ttf", DEF_FONT_SIZE)

    title_wrapped = textwrap.fill(title_text.strip(), width=34)
    def_wrapped = textwrap.fill(definition_text.strip(), width=44) if definition_text.strip() else ""

    pad = 14
    half = h // 2

    bbox_t = draw.multiline_textbbox((0, 0), title_wrapped, font=title_font, spacing=6)
    tw, th = bbox_t[2] - bbox_t[0], bbox_t[3] - bbox_t[1]
    tx = max(pad, (w - tw) // 2)
    ty = max(pad, (half - th) // 2)

    draw.multiline_text((tx + 2, ty + 2), title_wrapped, font=title_font, fill=(0, 0, 0, 160), spacing=6, align="center")
    draw.multiline_text((tx, ty), title_wrapped, font=title_font, fill=(255, 255, 255, 255), spacing=6, align="center")

    if def_wrapped:
        bbox_d = draw.multiline_textbbox((0, 0), def_wrapped, font=def_font, spacing=6)
        dw, dh = bbox_d[2] - bbox_d[0], bbox_d[3] - bbox_d[1]
        dx = max(pad, (w - dw) // 2)
        dy = half + max(4, (half - dh) // 2)

        rect_pad = 10
        draw.rounded_rectangle(
            (dx - rect_pad, dy - rect_pad, dx + dw + rect_pad, dy + dh + rect_pad),
            radius=14,
            fill=(255, 255, 255, 35),
            outline=(255, 255, 255, 80),
            width=2,
        )
        draw.multiline_text((dx + 2, dy + 2), def_wrapped, font=def_font, fill=(0, 0, 0, 160), spacing=6, align="center")
        draw.multiline_text((dx, dy), def_wrapped, font=def_font, fill=(255, 255, 255, 255), spacing=6, align="center")

    return ImageClip(np.array(img)).with_duration(duration).with_position((0, 0))


# ----------------- IMAGE REGION ----------------- #
def _open_rgba_safe(path: str) -> Image.Image:
    img = Image.open(path)
    if img.mode != "RGBA":
        img = img.convert("RGBA")
    if "A" in img.getbands():
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        bg.alpha_composite(img)
        img = bg
    return img

def make_image_region_clip(path: str, duration: float) -> CompositeVideoClip:
    pil = _open_rgba_safe(path)

    bg = ImageOps.fit(pil, (FRAME_W, IMG_H), method=Image.LANCZOS, centering=(0.5, 0.5))
    bg = bg.filter(ImageFilter.GaussianBlur(radius=BLUR_RADIUS))
    bg = Image.alpha_composite(bg, Image.new("RGBA", (FRAME_W, IMG_H), (0, 0, 0, BLUR_DARKEN_ALPHA)))
    bg_clip = ImageClip(np.array(bg)).with_duration(duration).with_position((0, IMG_TOP))

    fg = pil.copy()
    fg.thumbnail((FRAME_W, IMG_H), Image.LANCZOS)
    canvas = Image.new("RGBA", (FRAME_W, IMG_H), (0, 0, 0, 0))
    x = (FRAME_W - fg.size[0]) // 2
    y = (IMG_H - fg.size[1]) // 2
    canvas.alpha_composite(fg, (x, y))
    fg_clip = ImageClip(np.array(canvas)).with_duration(duration).with_position((0, IMG_TOP))

    return CompositeVideoClip([bg_clip, fg_clip], size=(FRAME_W, FRAME_H)).with_duration(duration)

def bottom_bar(duration: float) -> ColorClip:
    return ColorClip(size=(FRAME_W, BOTTOM_H), color=(0, 0, 0)).with_duration(duration).with_position((0, IMG_TOP + IMG_H))


# ----------------- DEFINITION FOR TOP BAR ----------------- #
def build_definition_text(scene_text: str, concept_defs: Dict[str, str]) -> str:
    s = scene_text.strip()
    if not s or " means " not in s.lower():
        return ""

    sent_words = set(re.findall(r"\w+", _norm(s)))

    def match_word(word: str) -> bool:
        if word in sent_words:
            return True
        if word.endswith("s") and len(word) > 3 and word[:-1] in sent_words:
            return True
        if (word + "s") in sent_words:
            return True
        return False

    for cname, cdef in concept_defs.items():
        words = _norm(cname).split()
        if words and all(match_word(w) for w in words):
            return f"{cname.title()}: {cdef}"

    m = re.match(r"^\s*(.+?)\s+means\s+(.+)$", s, flags=re.IGNORECASE)
    if m:
        return f"{m.group(1).strip().title()}: {m.group(2).strip()}"

    return ""


# ----------------- BUILD ONE SCENE ----------------- #
def create_scene_clip(topic_title: str, scene_text: str, duration: float, scene_index: int, concept_defs: Dict[str, str]):
    images = find_scene_images(scene_index)

    if not images:
        img_clip = ColorClip(size=(FRAME_W, FRAME_H), color=(30, 30, 30)).with_duration(duration)
    else:
        seg_dur = duration / len(images)
        segs = []
        for i, p in enumerate(images):
            d = duration - seg_dur * (len(images) - 1) if i == len(images) - 1 else seg_dur
            segs.append(make_image_region_clip(p, d))
        img_clip = segs[0] if len(segs) == 1 else concatenate_videoclips(segs, method="compose")

    definition = build_definition_text(scene_text, concept_defs)
    top = make_top_bar_clip(topic_title, definition, duration)
    bottom = bottom_bar(duration)

    return CompositeVideoClip([img_clip, bottom, top], size=(FRAME_W, FRAME_H)).with_duration(duration)


# ----------------- VIDEO PIPELINE ----------------- #
def create_video_from_scenes(topic_title: str, scenes: List[str], audio_paths: List[str], concept_defs: Dict[str, str], output_path="kids_explainer.mp4"):
    clips = []
    for i, (txt, wav) in enumerate(zip(scenes, audio_paths), start=1):
        audio = AudioFileClip(wav)
        clip = create_scene_clip(topic_title, txt, audio.duration, i, concept_defs).with_audio(audio)
        clips.append(clip)

    final = concatenate_videoclips(clips, method="compose")
    final.write_videofile(output_path, fps=24, codec="libx264", audio_codec="aac", threads=4)
    print("[DONE]", output_path)


# ----------------- MAIN ----------------- #
def generate_kids_explainer_video(user_input: str):
    audience = detect_audience(user_input)

    core_topic = extract_core_topic_gpt(user_input)
    print(f"[INFO] Core topic: {core_topic!r}, audience: {audience}")

    concept_defs = extract_concepts_and_definitions(core_topic, audience)
    concept_names = list(concept_defs.keys())

    story = generate_kid_friendly_script(core_topic, concept_names, audience)
    story = enforce_means_lines(story, concept_names)
    print("\n[DEBUG] Story:\n", story)

    scenes = split_script_into_scenes(clean_script_for_tts(story))
    print("[INFO] Total scenes:", len(scenes))

    if ENABLE_AI_IMAGES:
        used_gemini = generate_ai_images_for_scenes(topic_title=core_topic.title(), scenes=scenes)
        print("[AI] Gemini images used?", used_gemini)

    audio_paths = generate_tts_audio_per_scene(scenes, "scene_audio")
    create_video_from_scenes(core_topic.title(), scenes, audio_paths, concept_defs, "kids_explainer.mp4")


def main():
    # CLI helper: list models
    if "--list-models" in sys.argv:
        if not GEMINI_API_KEY:
            print("GEMINI_API_KEY missing. Put it in .env or Environment Variables.")
            return
        c = make_gemini_client()
        if not c:
            print("Could not create Gemini client.")
            return
        # refresh global
        global gemini_client
        gemini_client = c

        names = list_gemini_models()
        print("\n=== GEMINI MODELS AVAILABLE FOR YOUR KEY ===")
        if not names:
            print("(none or cannot list)")
        else:
            for n in names:
                print(n)
        print("==========================================\n")
        return

    t = input("Enter ANY input (can be paragraph/story/messy): ")
    generate_kids_explainer_video(t)

if __name__ == "__main__":
    main()
