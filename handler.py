"""RunPod serverless handler for image tagging and classification.

Two engine families:

  * **wd14**   — booru / anime tagger family from SmilingWolf (ONNX), e.g.
                 `SmilingWolf/wd-v1-4-swinv2-tagger-v2`. Loads the ONNX
                 model and the ``selected_tags.csv`` from the same HF repo
                 and returns tags split into three buckets:
                 ``general`` / ``character`` / ``rating``.
  * **general** — generic image classifier from Hugging Face / timm, e.g.
                  ``google/vit-large-patch16-384``. Returns top-K labels
                  with softmax scores.

Tasks
-----
``tag``         WD14 -> tags above thresholds, optionally as a Stable
                Diffusion prompt string.
``classify``    General classifier -> top-K labels.
``categories``  WD14 -> full per-bucket dict (forced split).

Inputs
------
Single: ``image_url`` / ``image_b64``. Multiple: ``image_urls`` (list of
URLs) or ``images`` (typed objects ``{"type": "url"|"b64", "data": ...}``,
or plain strings).
"""
from __future__ import annotations

import base64
import io
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import requests

try:
    import runpod
except Exception:
    runpod = None

try:
    import numpy as np
except Exception as e:
    raise RuntimeError("numpy is required.") from e

try:
    from PIL import Image
except Exception as e:
    raise RuntimeError("Pillow is required.") from e

try:
    import onnxruntime as ort
except Exception:
    ort = None

try:
    from huggingface_hub import hf_hub_download
except Exception:
    hf_hub_download = None

try:
    import pandas as pd
except Exception:
    pd = None

try:
    import torch
except Exception:
    torch = None

try:
    import timm
except Exception:
    timm = None

try:
    from transformers import (
        AutoImageProcessor,
        AutoModelForImageClassification,
    )
except Exception:
    AutoImageProcessor = None
    AutoModelForImageClassification = None




def _to_py_scalar(x: Any) -> Any:
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    if isinstance(obj, bytes):
        return base64.b64encode(obj).decode("ascii")
    return _to_py_scalar(obj)




_WD14_CACHE: Dict[str, Dict[str, Any]] = {}

_HF_CACHE: Dict[Tuple[str, str], Dict[str, Any]] = {}


WD14_CAT_GENERAL = 0
WD14_CAT_ARTIST = 1
WD14_CAT_COPYRIGHT = 3
WD14_CAT_CHARACTER = 4
WD14_CAT_RATING = 9
_WD14_CAT_NAME = {
    WD14_CAT_GENERAL: "general",
    WD14_CAT_ARTIST: "artist",
    WD14_CAT_COPYRIGHT: "copyright",
    WD14_CAT_CHARACTER: "character",
    WD14_CAT_RATING: "rating",
}


def _cat_label(cat: int) -> str:
    return _WD14_CAT_NAME.get(int(cat), "general")




def _resolve_device(requested: Optional[str] = None) -> str:
    """Pick a torch device string for the general engine."""
    if requested:
        req = str(requested).lower()
        if req == "cpu":
            return "cpu"
        if req.startswith("cuda"):
            if torch is not None and torch.cuda.is_available():
                return requested
            return "cpu"
    if torch is not None and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _onnx_providers() -> List[str]:
    """Prefer CUDA -> CoreML -> CPU, but only what's actually available."""
    if ort is None:
        return ["CPUExecutionProvider"]
    try:
        avail = list(ort.get_available_providers())
    except Exception:
        return ["CPUExecutionProvider"]
    out: List[str] = []
    for p in ("CUDAExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider"):
        if p in avail:
            out.append(p)
    return out or avail or ["CPUExecutionProvider"]




def _read_selected_tags(csv_path: str) -> Tuple[List[str], List[int]]:
    """Parse selected_tags.csv into parallel lists of (name, category).

    Real WD14 CSVs have columns: ``tag_id,name,category,count`` (with
    header). The synthetic test fixture is two-column with no header. Try
    both forms -- fall back to no-header parsing on failure so either
    layout works.
    """
    if pd is None:
        import csv as _csv

        with open(csv_path, "r", encoding="utf-8") as f:
            reader = _csv.reader(f)
            rows = list(reader)
        if not rows:
            return [], []
        header = rows[0]
        if any(h.strip().lower() in {"name", "category", "tag_id"} for h in header):
            name_idx = next(
                (i for i, h in enumerate(header) if h.strip().lower() == "name"),
                1 if len(header) >= 2 else 0,
            )
            cat_idx = next(
                (i for i, h in enumerate(header) if h.strip().lower() == "category"),
                2 if len(header) >= 3 else 1,
            )
            data = rows[1:]
        else:
            name_idx, cat_idx = 0, 1
            data = rows
        names: List[str] = []
        cats: List[int] = []
        for r in data:
            if not r or len(r) <= max(name_idx, cat_idx):
                continue
            names.append(str(r[name_idx]))
            try:
                cats.append(int(r[cat_idx]))
            except Exception:
                cats.append(0)
        return names, cats

    try:
        df = pd.read_csv(csv_path)
        cols_lower = {str(c).lower(): c for c in getattr(df, "columns", [])}
        if "name" in cols_lower and "category" in cols_lower:
            names = [str(x) for x in df[cols_lower["name"]]]
            cats = [int(x) for x in df[cols_lower["category"]]]
            return names, cats
    except Exception:
        pass
    df = pd.read_csv(csv_path, header=None, names=["name", "category"])
    names = [str(x) for x in df["name"]]
    cats = [int(x) for x in df["category"]]
    return names, cats


def get_wd14(model_name: str) -> Dict[str, Any]:
    """Load (or return cached) ONNX session + labels for a WD14 model.

    Raises RuntimeError if onnxruntime or huggingface_hub is unavailable.
    """
    if model_name in _WD14_CACHE:
        return _WD14_CACHE[model_name]
    if ort is None:
        raise RuntimeError("onnxruntime is required for the wd14 engine.")
    if hf_hub_download is None:
        raise RuntimeError("huggingface_hub is required for the wd14 engine.")

    onnx_path = hf_hub_download(repo_id=model_name, filename="model.onnx")
    csv_path = hf_hub_download(repo_id=model_name, filename="selected_tags.csv")

    session = ort.InferenceSession(onnx_path, providers=_onnx_providers())
    input_meta = session.get_inputs()[0]
    input_name = input_meta.name
    shape = list(getattr(input_meta, "shape", []) or [])
    input_size = 448
    if len(shape) >= 3:
        for v in shape[1:3]:
            try:
                v_int = int(v)
            except Exception:
                continue
            if v_int > 0:
                input_size = v_int
                break

    names, cats = _read_selected_tags(csv_path)

    entry = {
        "session": session,
        "input_name": input_name,
        "input_size": input_size,
        "labels": names,
        "categories": cats,
    }
    _WD14_CACHE[model_name] = entry
    return entry




def _wd14_preprocess(image: Image.Image, target: int) -> np.ndarray:
    """WD14 preprocessing: pad to square (white bg), resize, BGR float32.

    Returns a (1, H, W, 3) array.
    """
    image = image.convert("RGB")
    w, h = image.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), (255, 255, 255))
    canvas.paste(image, ((side - w) // 2, (side - h) // 2))
    if (side, side) != (target, target):
        canvas = canvas.resize((target, target), Image.BICUBIC)
    arr = np.asarray(canvas, dtype=np.float32)
    arr = arr[..., ::-1]
    return np.expand_dims(arr, axis=0)


def _wd14_run(entry: Dict[str, Any], image: Image.Image) -> np.ndarray:
    """Forward an image through a WD14 ONNX session, return a flat (N,) probs vec."""
    batch = _wd14_preprocess(image, int(entry["input_size"]))
    session = entry["session"]
    in_name = entry["input_name"]
    out = session.run(None, {in_name: batch})
    if not out:
        return np.zeros(0, dtype=np.float32)
    raw = out[0]
    if hasattr(raw, "numpy"):
        try:
            raw = raw.numpy()
        except Exception:
            pass
    arr = np.asarray(raw, dtype=np.float32).reshape(-1)
    return arr




def _set_inference_mode(model: Any) -> None:
    """Put a torch model in inference (no-dropout) mode if possible."""
    fn = getattr(model, "eval", None)
    if callable(fn):
        try:
            fn()
        except Exception:
            pass


def get_general(model_name: str, device: Optional[str] = None) -> Dict[str, Any]:
    """Load (or return cached) HF AutoModelForImageClassification + processor."""
    if AutoImageProcessor is None or AutoModelForImageClassification is None:
        raise RuntimeError(
            "transformers is required for the general engine."
        )
    if torch is None:
        raise RuntimeError("torch is required for the general engine.")
    dev = _resolve_device(device)
    key = (model_name, dev)
    if key in _HF_CACHE:
        return _HF_CACHE[key]

    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModelForImageClassification.from_pretrained(model_name)
    try:
        model = model.to(dev)
    except Exception:
        pass
    _set_inference_mode(model)

    id2label: Dict[int, str] = {}
    cfg = getattr(model, "config", None)
    raw_id2label = getattr(cfg, "id2label", None) if cfg is not None else None
    if isinstance(raw_id2label, dict):
        for k, v in raw_id2label.items():
            try:
                id2label[int(k)] = str(v)
            except Exception:
                continue

    entry = {
        "model": model,
        "processor": processor,
        "id2label": id2label,
        "device": dev,
    }
    _HF_CACHE[key] = entry
    return entry


def _to_numpy(t: Any) -> np.ndarray:
    """Convert a torch tensor (or arbitrary object) to a numpy float32 array."""
    if hasattr(t, "detach"):
        try:
            t = t.detach()
        except Exception:
            pass
    if hasattr(t, "cpu"):
        try:
            t = t.cpu()
        except Exception:
            pass
    if hasattr(t, "numpy"):
        try:
            return np.asarray(t.numpy(), dtype=np.float32)
        except Exception:
            pass
    return np.asarray(t, dtype=np.float32)


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=-1, keepdims=True)


def _general_run(entry: Dict[str, Any], image: Image.Image) -> Tuple[np.ndarray, Dict[int, str]]:
    """Forward an image through an HF image-classification model.

    Returns ``(probs, id2label)`` where probs is a 1-D numpy float32 array.
    """
    processor = entry["processor"]
    model = entry["model"]
    device = entry["device"]
    image = image.convert("RGB")

    proc_out = processor(images=image, return_tensors="pt")
    inputs: Dict[str, Any] = {}
    if isinstance(proc_out, dict):
        for k, v in proc_out.items():
            if hasattr(v, "to"):
                try:
                    inputs[k] = v.to(device)
                except Exception:
                    inputs[k] = v
            else:
                inputs[k] = v
    else:
        pixel_values = getattr(proc_out, "pixel_values", proc_out)
        if hasattr(pixel_values, "to"):
            try:
                pixel_values = pixel_values.to(device)
            except Exception:
                pass
        inputs["pixel_values"] = pixel_values

    if torch is not None and hasattr(torch, "no_grad"):
        ctx = torch.no_grad()
    else:
        class _NullCtx:
            def __enter__(self):
                return None

            def __exit__(self, *a):
                return False

        ctx = _NullCtx()

    with ctx:
        out = model(**inputs)

    logits = getattr(out, "logits", out)
    arr = _to_numpy(logits).reshape(-1)
    probs = _softmax(arr)
    return probs, entry["id2label"]




_DATA_URI_RE = re.compile(r"^data:([^;,]+);base64,(.+)$", re.IGNORECASE | re.DOTALL)


def download_bytes(url: str, timeout: int = 60) -> bytes:
    proxies = None
    if "127.0.0.1" in url or "localhost" in url:
        proxies = {"http": "", "https": ""}
    resp = requests.get(url, timeout=timeout, proxies=proxies)
    resp.raise_for_status()
    return resp.content


def decode_image_b64(s: str) -> bytes:
    if not isinstance(s, str) or not s:
        raise ValueError("image base64 data must be a non-empty string")
    m = _DATA_URI_RE.match(s.strip())
    payload = m.group(2) if m else s
    payload = "".join(payload.split())
    try:
        return base64.b64decode(payload, validate=False)
    except Exception as e:
        raise ValueError(f"invalid base64 image data: {e}") from e


def collect_inputs(inp: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Normalize image inputs into an ordered list of typed items.

    Accepted top-level keys:
      * ``image_url``  -- single URL string
      * ``image_urls`` -- list of URL strings (or single string)
      * ``image_b64``  -- single base64 / data-URI string
      * ``images``     -- list of typed objects ``{"type":"url"|"b64",
                          "data":"..."}`` or plain strings (auto-detected)
    """
    items: List[Dict[str, Any]] = []

    single_url = inp.get("image_url")
    if isinstance(single_url, str) and single_url:
        items.append({"kind": "image_url", "url": single_url})

    many = inp.get("image_urls")
    if isinstance(many, str):
        many = [many]
    for u in many or []:
        if isinstance(u, str) and u:
            items.append({"kind": "image_url", "url": u})

    single_b64 = inp.get("image_b64")
    if isinstance(single_b64, str) and single_b64:
        try:
            items.append({"kind": "image_b64", "bytes": decode_image_b64(single_b64)})
        except Exception as e:
            items.append({"kind": "image_b64", "error": str(e)})

    images = inp.get("images") or []
    if isinstance(images, (dict, str)):
        images = [images]
    for i, img in enumerate(images):
        if isinstance(img, str) and img:
            s = img.strip()
            if s.startswith(("http://", "https://")):
                items.append({"kind": "image_url", "url": s})
            else:
                try:
                    items.append(
                        {"kind": "image_b64", "bytes": decode_image_b64(s)}
                    )
                except Exception as e:
                    items.append({"kind": "image_b64", "error": str(e)})
            continue
        if not isinstance(img, dict):
            items.append(
                {"kind": "image_b64", "error": f"images[{i}] is not an object/string"}
            )
            continue
        t = img.get("type")
        data = img.get("data")
        if t == "url":
            if not isinstance(data, str) or not data:
                items.append(
                    {"kind": "image_url", "error": f"images[{i}].data missing"}
                )
            else:
                items.append({"kind": "image_url", "url": data})
        elif t == "b64":
            try:
                items.append(
                    {"kind": "image_b64", "bytes": decode_image_b64(data)}
                )
            except Exception as e:
                items.append({"kind": "image_b64", "error": str(e)})
        else:
            items.append(
                {
                    "kind": "image_b64",
                    "error": f"images[{i}].type must be 'url' or 'b64'",
                }
            )

    return items


def load_pil_image(item: Dict[str, Any]) -> Image.Image:
    """Fetch + open the input item as a PIL RGB image."""
    if "error" in item:
        raise ValueError(item["error"])
    if item["kind"] == "image_url":
        data = download_bytes(item["url"])
    else:
        data = item["bytes"]
    with Image.open(io.BytesIO(data)) as im:
        return im.convert("RGB").copy()




_VALID_ENGINES = {"wd14", "general", "auto"}
_VALID_TASKS = {"tag", "classify", "categories"}


def _infer_engine_from_model(model_name: str) -> str:
    """Heuristic: SmilingWolf / 'wd' models -> wd14, else general."""
    if not model_name:
        return "general"
    m = model_name.lower()
    if m.startswith("smilingwolf/") or "wd-v1-4" in m or "wd-eva02" in m or "/wd-" in m:
        return "wd14"
    return "general"


def resolve_engine(engine: str, model_name: str, task: str) -> str:
    """Decide the engine to use based on engine flag + model + task."""
    engine = (engine or "auto").lower()
    if engine not in _VALID_ENGINES:
        raise ValueError(
            f"engine must be one of {sorted(_VALID_ENGINES)}, got {engine!r}"
        )
    if task == "categories":
        return "wd14"
    if engine == "auto":
        if task == "classify":
            return "general"
        if task == "tag":
            return "wd14"
        return _infer_engine_from_model(model_name)
    return engine




def _format_tag(name: str) -> str:
    """Convert booru-style 'long_tag_name' to 'long tag name'."""
    return str(name).replace("_", " ")


def filter_wd14_tags(
    probs: np.ndarray,
    labels: List[str],
    categories: List[int],
    general_threshold: float = 0.35,
    character_threshold: float = 0.85,
    include_ratings: bool = True,
    rating_threshold: Optional[float] = None,
) -> Dict[str, Dict[str, float]]:
    """Apply per-bucket thresholds and return ``{bucket: {tag: score}}``.

    Buckets: ``general`` (cat 0), ``character`` (cat 4), ``rating`` (cat 9),
    plus ``artist`` (1) and ``copyright`` (3) if present and over the
    general threshold.
    """
    out: Dict[str, Dict[str, float]] = {
        "general": {},
        "character": {},
        "rating": {},
    }
    n = min(len(probs), len(labels), len(categories))
    for i in range(n):
        score = float(probs[i])
        cat = int(categories[i])
        name = labels[i]
        if cat == WD14_CAT_RATING:
            if not include_ratings:
                continue
            if rating_threshold is not None and score < float(rating_threshold):
                continue
            out["rating"][name] = score
            continue
        if cat == WD14_CAT_CHARACTER:
            if score < float(character_threshold):
                continue
            out["character"][name] = score
            continue
        if cat == WD14_CAT_GENERAL:
            if score < float(general_threshold):
                continue
            out["general"][name] = score
            continue
        if cat in (WD14_CAT_ARTIST, WD14_CAT_COPYRIGHT):
            if score < float(general_threshold):
                continue
            bucket = _cat_label(cat)
            out.setdefault(bucket, {})
            out[bucket][name] = score
            continue
        if score >= float(general_threshold):
            bucket = _cat_label(cat)
            out.setdefault(bucket, {})
            out[bucket][name] = score
    return out


def tags_to_prompt_string(
    tags: Dict[str, Dict[str, float]],
    include_buckets: Tuple[str, ...] = ("general", "character"),
) -> str:
    """Flatten a tags dict into a comma-separated SD-prompt string.

    Tags are sorted by score (desc), underscores replaced with spaces, and
    duplicates dropped (first occurrence wins).
    """
    flat: List[Tuple[str, float]] = []
    seen: set = set()
    for bucket in include_buckets:
        items = tags.get(bucket) or {}
        for name, score in items.items():
            if name in seen:
                continue
            seen.add(name)
            flat.append((name, float(score)))
    flat.sort(key=lambda t: -t[1])
    return ", ".join(_format_tag(n) for n, _ in flat)


def topk_classify(
    probs: np.ndarray, id2label: Dict[int, str], top_k: int = 10
) -> Dict[str, Any]:
    """Return ``{labels: [...], scores: [...], top: {...}}`` sorted by score desc."""
    if probs.size == 0:
        return {"labels": [], "scores": [], "top": None}
    k = max(1, min(int(top_k), int(probs.shape[-1])))
    idx = np.argsort(-probs)[:k]
    labels = [id2label.get(int(i), str(int(i))) for i in idx]
    scores = [float(probs[int(i)]) for i in idx]
    top = {"label": labels[0], "score": scores[0]} if labels else None
    return {"labels": labels, "scores": scores, "top": top}




def process_wd14_image(
    item: Dict[str, Any],
    entry: Dict[str, Any],
    params: Dict[str, Any],
    comma_format: bool,
    image_index: int,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {"input": {"kind": item["kind"], "index": image_index}}
    if item["kind"] == "image_url":
        out["input"]["url"] = item.get("url")
    if "error" in item:
        out["error"] = item["error"]
        return out

    try:
        image = load_pil_image(item)
    except Exception as e:
        out["error"] = f"fetch/decode failed: {e}"
        return out

    out["image_size"] = list(image.size)

    try:
        probs = _wd14_run(entry, image)
    except Exception as e:
        out["error"] = f"inference failed: {e}"
        return out

    tags = filter_wd14_tags(
        probs,
        entry["labels"],
        entry["categories"],
        general_threshold=float(params.get("general_threshold", 0.35)),
        character_threshold=float(params.get("character_threshold", 0.85)),
        include_ratings=bool(params.get("include_ratings", True)),
        rating_threshold=params.get("rating_threshold"),
    )
    out["tags"] = tags

    if comma_format:
        out["prompt_string"] = tags_to_prompt_string(
            tags,
            include_buckets=tuple(
                params.get("prompt_buckets") or ("general", "character")
            ),
        )

    return out


def process_general_image(
    item: Dict[str, Any],
    entry: Dict[str, Any],
    params: Dict[str, Any],
    image_index: int,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {"input": {"kind": item["kind"], "index": image_index}}
    if item["kind"] == "image_url":
        out["input"]["url"] = item.get("url")
    if "error" in item:
        out["error"] = item["error"]
        return out

    try:
        image = load_pil_image(item)
    except Exception as e:
        out["error"] = f"fetch/decode failed: {e}"
        return out

    out["image_size"] = list(image.size)

    try:
        probs, id2label = _general_run(entry, image)
    except Exception as e:
        out["error"] = f"inference failed: {e}"
        return out

    classification = topk_classify(
        probs, id2label, top_k=int(params.get("classify_top_k", 10))
    )
    out.update(classification)
    return out




_DEFAULT_WD14 = "SmilingWolf/wd-v1-4-swinv2-tagger-v2"
_DEFAULT_GENERAL = "google/vit-large-patch16-384"


def _default_model_for(engine: str) -> str:
    if engine == "wd14":
        return os.getenv("TAG_MODEL", _DEFAULT_WD14)
    return os.getenv("TAG_MODEL", _DEFAULT_GENERAL)




def handler(event: Dict[str, Any]) -> Dict[str, Any]:
    inp = event.get("input") or {}

    items = collect_inputs(inp)
    if not items:
        return {
            "error": "Missing image input. Provide 'image_url', 'image_urls', "
            "'image_b64', or 'images'."
        }

    task = str(inp.get("task") or "tag").lower()
    if task not in _VALID_TASKS:
        return {
            "error": f"Unknown task {task!r}. Valid: {sorted(_VALID_TASKS)}"
        }

    requested_engine = str(
        inp.get("engine") or os.getenv("TAG_ENGINE") or "auto"
    ).lower()
    if requested_engine not in _VALID_ENGINES:
        return {
            "error": f"Unknown engine {requested_engine!r}. Valid: {sorted(_VALID_ENGINES)}"
        }

    explicit_model = inp.get("model")
    provisional_model = explicit_model or os.getenv("TAG_MODEL") or _DEFAULT_WD14
    try:
        engine = resolve_engine(requested_engine, provisional_model, task)
    except ValueError as e:
        return {"error": str(e)}

    if explicit_model:
        model_name = explicit_model
    else:
        env_model = os.getenv("TAG_MODEL")
        if env_model and _infer_engine_from_model(env_model) == engine:
            model_name = env_model
        else:
            model_name = _default_model_for(engine)

    include_ratings_default = True if task == "categories" else bool(inp.get("include_ratings", True))

    params: Dict[str, Any] = {
        "general_threshold": float(inp.get("general_threshold", 0.35)),
        "character_threshold": float(inp.get("character_threshold", 0.85)),
        "rating_threshold": inp.get("rating_threshold"),
        "include_ratings": include_ratings_default,
        "classify_top_k": int(inp.get("classify_top_k", inp.get("top_k", 10))),
        "prompt_buckets": inp.get("prompt_buckets"),
    }
    comma_format = bool(inp.get("comma_format", False))

    device_req = inp.get("device")

    try:
        if engine == "wd14":
            entry = get_wd14(model_name)
        else:
            entry = get_general(model_name, device=device_req)
    except Exception as e:
        return {
            "error": f"model load failed: {e}",
            "model": model_name,
            "engine": engine,
        }

    results: List[Dict[str, Any]] = []
    for i, item in enumerate(items):
        try:
            if engine == "wd14":
                results.append(
                    process_wd14_image(
                        item,
                        entry,
                        params,
                        comma_format=comma_format,
                        image_index=i,
                    )
                )
            else:
                results.append(
                    process_general_image(item, entry, params, image_index=i)
                )
        except Exception as e:
            results.append(
                {
                    "input": {"kind": item.get("kind"), "index": i},
                    "error": f"unexpected failure: {e}",
                }
            )

    response: Dict[str, Any] = {
        "results": results,
        "task": task,
        "engine": engine,
        "model": model_name,
        "params": {
            "general_threshold": params["general_threshold"],
            "character_threshold": params["character_threshold"],
            "rating_threshold": params["rating_threshold"],
            "include_ratings": params["include_ratings"],
            "classify_top_k": params["classify_top_k"],
            "comma_format": comma_format,
        },
        "n_images": len(items),
    }
    if engine == "general":
        response["device"] = entry.get("device")
    return json_safe(response)


if runpod is not None and __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
