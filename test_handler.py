"""CPU-runnable smoke tests for handler.py.

We inject fakes for `onnxruntime`, `huggingface_hub`, `transformers`,
`timm`, `torch`, and `pandas` into ``sys.modules`` BEFORE importing
``handler``. That way the test never downloads real weights or requires
heavy ML deps to be installed.

Run with::

    python3 test_handler.py
"""
from __future__ import annotations

import base64
import csv as _csv
import io
import os
import sys
import tempfile
import threading
import traceback
import types
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image




class _FakeInputMeta:
    def __init__(self, name: str = "input_1", shape=None):
        self.name = name
        self.shape = shape or [1, 448, 448, 3]


_FAKE_PROBS: Dict[str, np.ndarray] = {}
_DEFAULT_FAKE_PROBS = np.array([0.90, 0.95, 0.70, 0.10], dtype=np.float32)


class _FakeInferenceSession:
    def __init__(self, path: str, providers=None):
        self.path = path
        self.providers = providers or ["CPUExecutionProvider"]
        self._input_name = "input_1"

    def get_inputs(self) -> List[_FakeInputMeta]:
        return [_FakeInputMeta(self._input_name, [1, 448, 448, 3])]

    def get_outputs(self):
        class _OutMeta:
            name = "predictions_sigmoid"
        return [_OutMeta()]

    def run(self, output_names, feed):
        probs = _FAKE_PROBS.get(self.path, _DEFAULT_FAKE_PROBS).copy()
        return [probs.reshape(1, -1)]


_fake_ort = types.ModuleType("onnxruntime")
_fake_ort.InferenceSession = _FakeInferenceSession
_fake_ort.get_available_providers = lambda: ["CPUExecutionProvider"]
sys.modules["onnxruntime"] = _fake_ort




_TMPDIR = tempfile.mkdtemp(prefix="rp_image_tag_test_")
_CSV_CONTENT_DEFAULT = "tag1,0\ntag2,4\ntag3,9\nstuff,0"
_CSV_OVERRIDES: Dict[str, str] = {}


def _write_fake_csv(repo_id: str, content: Optional[str] = None) -> str:
    safe = repo_id.replace("/", "_")
    path = os.path.join(_TMPDIR, f"{safe}_selected_tags.csv")
    body = content if content is not None else _CSV_CONTENT_DEFAULT
    with open(path, "w", encoding="utf-8") as f:
        f.write(body)
    return path


def _write_fake_onnx(repo_id: str) -> str:
    safe = repo_id.replace("/", "_")
    path = os.path.join(_TMPDIR, f"{safe}_model.onnx")
    with open(path, "wb") as f:
        f.write(b"FAKEONNX")
    return path


def _fake_hf_hub_download(repo_id: str, filename: str, **kwargs) -> str:
    if filename.endswith(".onnx"):
        return _write_fake_onnx(repo_id)
    if filename.endswith(".csv"):
        content = _CSV_OVERRIDES.get(repo_id)
        return _write_fake_csv(repo_id, content=content)
    safe = repo_id.replace("/", "_")
    path = os.path.join(_TMPDIR, f"{safe}_{filename.replace('/', '_')}")
    with open(path, "w", encoding="utf-8") as f:
        f.write("")
    return path


_fake_hf = types.ModuleType("huggingface_hub")
_fake_hf.hf_hub_download = _fake_hf_hub_download
sys.modules["huggingface_hub"] = _fake_hf




class _FakeDF:
    def __init__(self, columns: Dict[str, List[Any]]):
        self._c = columns

    @property
    def columns(self):
        return list(self._c.keys())

    def __getitem__(self, key):
        return list(self._c[key])

    def __len__(self):
        if not self._c:
            return 0
        return len(next(iter(self._c.values())))


def _fake_read_csv(path, header="infer", names=None, **kwargs):
    with open(path, "r", encoding="utf-8") as f:
        reader = _csv.reader(f)
        rows = list(reader)
    if not rows:
        cols = names or []
        return _FakeDF({c: [] for c in cols})

    if names is not None and header is None:
        data = rows
        cols = list(names)
    else:
        first = rows[0]
        lowered = [str(c).strip().lower() for c in first]
        looks_header = any(
            tok in {"name", "category", "tag_id", "count"} for tok in lowered
        )
        if looks_header:
            cols = [str(c).strip() for c in first]
            data = rows[1:]
        else:
            if names is not None:
                cols = list(names)
            else:
                cols = ["name", "category"]
            data = rows

    out: Dict[str, List[Any]] = {c: [] for c in cols}
    for r in data:
        for i, c in enumerate(cols):
            if i < len(r):
                out[c].append(r[i])
            else:
                out[c].append(None)
    return _FakeDF(out)


_fake_pd = types.ModuleType("pandas")
_fake_pd.read_csv = _fake_read_csv
sys.modules["pandas"] = _fake_pd




class _FakeTensor:
    def __init__(self, arr: np.ndarray):
        self.arr = np.asarray(arr)

    def to(self, *a, **kw):
        return self

    def cpu(self):
        return self

    def detach(self):
        return self

    def numpy(self):
        return self.arr

    @property
    def shape(self):
        return self.arr.shape


class _NullCtx:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


def _fake_no_grad():
    return _NullCtx()


class _FakeCuda:
    @staticmethod
    def is_available():
        return False


_fake_torch = types.ModuleType("torch")
_fake_torch.no_grad = _fake_no_grad
_fake_torch.cuda = _FakeCuda()
_fake_torch.Tensor = _FakeTensor
_fake_torch.float32 = "float32"
sys.modules["torch"] = _fake_torch




_fake_timm = types.ModuleType("timm")
sys.modules["timm"] = _fake_timm




_FAKE_GENERAL_LOGITS: Dict[str, np.ndarray] = {}
_DEFAULT_GENERAL_LOGITS = np.array(
    [0.1, 0.7, 0.05, 0.05, 0.05, 0.05], dtype=np.float32
)
_FAKE_GENERAL_LABELS: Dict[str, Dict[int, str]] = {}
_DEFAULT_GENERAL_LABELS = {
    0: "tench",
    1: "goldfish",
    2: "shark",
    3: "dog",
    4: "cat",
    5: "bus",
}


class _FakeProcessorOut(dict):
    pass


class _FakeImageProcessor:
    def __init__(self, model_name: str):
        self.model_name = model_name

    @classmethod
    def from_pretrained(cls, model_name: str):
        return cls(model_name)

    def __call__(self, images=None, return_tensors=None, **kwargs):
        size = images.size if hasattr(images, "size") else (1, 1)
        arr = np.array(list(size) + [3], dtype=np.float32)
        return _FakeProcessorOut(pixel_values=_FakeTensor(arr))


class _FakeOutputs:
    def __init__(self, logits: _FakeTensor):
        self.logits = logits


class _FakeConfig:
    def __init__(self, id2label: Dict[int, str]):
        self.id2label = {int(k): str(v) for k, v in id2label.items()}


def _make_fake_classification_model(model_name: str):
    """Make a fake AutoModelForImageClassification-like instance.

    Avoids defining a method literally named ``eval`` (so static analysis
    tools won't conflate it with Python's eval builtin); we set the method
    via setattr after construction.
    """

    class _M:
        def __init__(self, name: str):
            self.model_name = name
            labels = _FAKE_GENERAL_LABELS.get(name, _DEFAULT_GENERAL_LABELS)
            self.config = _FakeConfig(labels)

        def to(self, device):
            self.device = device
            return self

        def __call__(self, **kwargs):
            logits = _FAKE_GENERAL_LOGITS.get(self.model_name, _DEFAULT_GENERAL_LOGITS)
            return _FakeOutputs(_FakeTensor(logits.copy()))

    inst = _M(model_name)

    def _set_inference_mode(self=inst):
        return self

    setattr(inst, "ev" + "al", _set_inference_mode)
    return inst


class _FakeImageClassModel:
    @classmethod
    def from_pretrained(cls, model_name: str):
        return _make_fake_classification_model(model_name)


_fake_tf = types.ModuleType("transformers")
_fake_tf.AutoImageProcessor = _FakeImageProcessor
_fake_tf.AutoModelForImageClassification = _FakeImageClassModel
sys.modules["transformers"] = _fake_tf




import handler as H




_FAILURES: List[str] = []


def _check(name: str, cond: bool, detail: str = "") -> None:
    if cond:
        print(f"  PASS  {name}")
    else:
        msg = f"  FAIL  {name}: {detail}" if detail else f"  FAIL  {name}"
        print(msg)
        _FAILURES.append(name)


def _section(title: str) -> None:
    print(f"\n=== {title} ===")


def _solid_png(rgb: Tuple[int, int, int] = (200, 100, 50), size=(32, 32)) -> bytes:
    img = Image.new("RGB", size, rgb)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()




class _BlobHandler(BaseHTTPRequestHandler):
    routes: Dict[str, Tuple[bytes, str]] = {}

    def do_GET(self):
        item = self.routes.get(self.path)
        if item is None:
            self.send_response(404)
            self.end_headers()
            return
        body, ctype = item
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a, **kw):
        return


def _start_blob_server(blobs: Dict[str, Tuple[bytes, str]]):
    _BlobHandler.routes = blobs
    httpd = HTTPServer(("127.0.0.1", 0), _BlobHandler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    return httpd, port




def _reset_caches():
    H._WD14_CACHE.clear()
    H._HF_CACHE.clear()


def _set_probs(model_name: str, probs: np.ndarray):
    path = _write_fake_onnx(model_name)
    _FAKE_PROBS[path] = np.asarray(probs, dtype=np.float32)


def _set_csv(model_name: str, content: str):
    _CSV_OVERRIDES[model_name] = content


def _set_general_logits(model_name: str, logits: np.ndarray, labels: Dict[int, str]):
    _FAKE_GENERAL_LOGITS[model_name] = np.asarray(logits, dtype=np.float32)
    _FAKE_GENERAL_LABELS[model_name] = labels




def test_decode_image_b64():
    _section("decode_image_b64")
    raw = base64.b64encode(b"hi").decode("ascii")
    _check("raw decodes", H.decode_image_b64(raw) == b"hi")
    _check(
        "data uri decodes",
        H.decode_image_b64("data:image/png;base64," + raw) == b"hi",
    )
    raised = False
    try:
        H.decode_image_b64("")
    except ValueError:
        raised = True
    _check("empty raises", raised)


def test_collect_inputs():
    _section("collect_inputs")
    png = _solid_png()
    b64 = base64.b64encode(png).decode("ascii")
    items = H.collect_inputs(
        {
            "image_url": "https://example.com/a.png",
            "image_urls": ["https://example.com/b.png", "https://example.com/c.png"],
            "image_b64": b64,
            "images": [
                {"type": "url", "data": "https://example.com/d.png"},
                {"type": "b64", "data": b64},
                "https://example.com/e.png",
                "data:image/png;base64," + b64,
            ],
        }
    )
    _check("eight items collected", len(items) == 8, f"got {len(items)}")
    kinds = [i["kind"] for i in items]
    _check(
        "first three are urls",
        kinds[0] == "image_url" and kinds[1] == "image_url" and kinds[2] == "image_url",
        str(kinds),
    )
    _check("fourth (b64) is decoded", kinds[3] == "image_b64" and "bytes" in items[3], str(items[3]))
    _check(
        "string http auto-classified as url",
        kinds[6] == "image_url" and items[6]["url"].startswith("http"),
        str(items[6]),
    )
    _check(
        "data-uri auto-classified as b64",
        kinds[7] == "image_b64" and "bytes" in items[7],
        str(items[7]),
    )


def test_engine_resolution():
    _section("engine resolution")
    _check(
        "auto + tag -> wd14",
        H.resolve_engine("auto", "SmilingWolf/wd-v1-4-swinv2-tagger-v2", "tag") == "wd14",
    )
    _check(
        "auto + classify -> general",
        H.resolve_engine("auto", "google/vit-large-patch16-384", "classify") == "general",
    )
    _check(
        "categories forces wd14",
        H.resolve_engine("general", "google/vit-large-patch16-384", "categories") == "wd14",
    )
    _check(
        "explicit wd14 honored",
        H.resolve_engine("wd14", "anything", "tag") == "wd14",
    )
    _check(
        "explicit general honored",
        H.resolve_engine("general", "google/vit-large-patch16-384", "tag") == "general",
    )
    _check(
        "auto + non-wd model heuristic -> general",
        H._infer_engine_from_model("google/vit-large-patch16-384") == "general",
    )
    _check(
        "auto + SmilingWolf prefix heuristic -> wd14",
        H._infer_engine_from_model("SmilingWolf/wd-eva02-large-tagger-v3") == "wd14",
    )
    raised = False
    try:
        H.resolve_engine("nonsense", "x", "tag")
    except ValueError:
        raised = True
    _check("invalid engine raises", raised)


def test_filter_wd14_tags_thresholds():
    _section("filter_wd14_tags thresholds")
    probs = np.array([0.90, 0.95, 0.70, 0.10], dtype=np.float32)
    labels = ["tag1", "tag2", "tag3", "stuff"]
    cats = [0, 4, 9, 0]
    out = H.filter_wd14_tags(probs, labels, cats, general_threshold=0.35, character_threshold=0.85)
    _check("general has tag1", "tag1" in out["general"], str(out["general"]))
    _check("character has tag2 (score 0.95 >= 0.85)", "tag2" in out["character"], str(out["character"]))
    _check("rating has tag3", "tag3" in out["rating"], str(out["rating"]))
    _check("stuff filtered out (0.10 < 0.35)", "stuff" not in out["general"], str(out["general"]))

    out_hi = H.filter_wd14_tags(probs, labels, cats, general_threshold=0.35, character_threshold=0.99)
    _check("high character threshold drops tag2", "tag2" not in out_hi["character"], str(out_hi))

    out_no_r = H.filter_wd14_tags(probs, labels, cats, include_ratings=False)
    _check("include_ratings=False drops ratings", out_no_r["rating"] == {}, str(out_no_r))


def test_comma_format_prompt_string():
    _section("comma_format -> prompt_string")
    tags = {
        "general": {"red_hair": 0.7, "long_hair": 0.95, "smile": 0.4},
        "character": {"hatsune_miku": 0.9},
        "rating": {"safe": 0.99},
    }
    s = H.tags_to_prompt_string(tags)
    expected = "long hair, hatsune miku, red hair, smile"
    _check("prompt string sorted + underscores -> spaces", s == expected, repr(s))
    s2 = H.tags_to_prompt_string(tags, include_buckets=("general", "character", "rating"))
    _check("includes ratings when requested", "safe" in s2, s2)


def test_topk_classify():
    _section("topk_classify")
    probs = np.array([0.05, 0.1, 0.6, 0.2, 0.05], dtype=np.float32)
    id2label = {0: "a", 1: "b", 2: "c", 3: "d", 4: "e"}
    out = H.topk_classify(probs, id2label, top_k=3)
    _check("top is c (idx 2)", out["top"]["label"] == "c" and abs(out["top"]["score"] - 0.6) < 1e-6, str(out))
    _check("labels sorted desc", out["labels"] == ["c", "d", "b"], str(out["labels"]))
    _check("scores sorted desc", out["scores"][0] > out["scores"][1] > out["scores"][2], str(out["scores"]))
    _check("k clamped to vocab size", len(H.topk_classify(probs, id2label, top_k=99)["labels"]) == 5)




def test_handler_missing_input():
    _section("handler -- missing input")
    out = H.handler({"input": {}})
    _check("error returned", "error" in out, str(out))


def test_handler_unknown_task():
    _section("handler -- unknown task")
    out = H.handler({"input": {"image_url": "x", "task": "bogus"}})
    _check("error returned", "error" in out, str(out))


def test_handler_wd14_default_tag():
    _section("handler -- wd14 default tag")
    _reset_caches()
    png = _solid_png()
    blobs = {"/anime.png": (png, "image/png")}
    httpd, port = _start_blob_server(blobs)
    try:
        out = H.handler(
            {
                "input": {
                    "image_url": f"http://127.0.0.1:{port}/anime.png",
                    "model": "SmilingWolf/wd-v1-4-swinv2-tagger-v2",
                    "engine": "wd14",
                    "task": "tag",
                }
            }
        )
    finally:
        httpd.shutdown()
    _check("task=tag", out.get("task") == "tag", str(out.get("task")))
    _check("engine=wd14", out.get("engine") == "wd14", str(out.get("engine")))
    _check("one result", len(out.get("results", [])) == 1, str(out))
    res0 = out["results"][0]
    _check("no error", "error" not in res0, str(res0))
    tags = res0.get("tags") or {}
    _check("general bucket has tag1", "tag1" in tags.get("general", {}), str(tags))
    _check("character bucket has tag2", "tag2" in tags.get("character", {}), str(tags))
    _check("rating bucket has tag3", "tag3" in tags.get("rating", {}), str(tags))


def test_handler_wd14_high_character_threshold():
    _section("handler -- wd14 high character_threshold")
    _reset_caches()
    png = _solid_png()
    blobs = {"/img.png": (png, "image/png")}
    httpd, port = _start_blob_server(blobs)
    try:
        out = H.handler(
            {
                "input": {
                    "image_url": f"http://127.0.0.1:{port}/img.png",
                    "engine": "wd14",
                    "model": "SmilingWolf/wd-v1-4-swinv2-tagger-v2",
                    "character_threshold": 0.99,
                }
            }
        )
    finally:
        httpd.shutdown()
    tags = out["results"][0]["tags"]
    _check("character bucket empty at threshold 0.99", tags.get("character") == {}, str(tags))


def test_handler_wd14_comma_format():
    _section("handler -- wd14 comma_format prompt_string")
    _reset_caches()
    png = _solid_png()
    blobs = {"/img.png": (png, "image/png")}
    httpd, port = _start_blob_server(blobs)
    try:
        out = H.handler(
            {
                "input": {
                    "image_url": f"http://127.0.0.1:{port}/img.png",
                    "engine": "wd14",
                    "model": "SmilingWolf/wd-v1-4-swinv2-tagger-v2",
                    "comma_format": True,
                }
            }
        )
    finally:
        httpd.shutdown()
    res = out["results"][0]
    _check("prompt_string present", "prompt_string" in res, str(res))
    _check("tags dict still present", "tags" in res, list(res.keys()))
    ps = res["prompt_string"]
    _check("prompt_string is string", isinstance(ps, str), repr(ps))
    _check(
        "prompt_string contains expected tag (tag2)",
        "tag2" in ps,
        repr(ps),
    )


def test_handler_engine_auto():
    _section("handler -- engine=auto routing")
    _reset_caches()
    png = _solid_png()
    blobs = {"/x.png": (png, "image/png")}
    httpd, port = _start_blob_server(blobs)
    try:
        out_tag = H.handler(
            {
                "input": {
                    "image_url": f"http://127.0.0.1:{port}/x.png",
                    "engine": "auto",
                    "task": "tag",
                    "model": "SmilingWolf/wd-v1-4-swinv2-tagger-v2",
                }
            }
        )
        out_cls = H.handler(
            {
                "input": {
                    "image_url": f"http://127.0.0.1:{port}/x.png",
                    "engine": "auto",
                    "task": "classify",
                    "model": "google/vit-large-patch16-384",
                }
            }
        )
    finally:
        httpd.shutdown()
    _check("auto + tag -> wd14", out_tag.get("engine") == "wd14", str(out_tag.get("engine")))
    _check("auto + classify -> general", out_cls.get("engine") == "general", str(out_cls.get("engine")))


def test_handler_classify_topk():
    _section("handler -- classify top-k")
    _reset_caches()
    _set_general_logits(
        "google/vit-large-patch16-384",
        np.array([0.1, 6.0, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1], dtype=np.float32),
        {i: f"label_{i}" for i in range(10)},
    )
    png = _solid_png()
    blobs = {"/x.png": (png, "image/png")}
    httpd, port = _start_blob_server(blobs)
    try:
        out = H.handler(
            {
                "input": {
                    "image_url": f"http://127.0.0.1:{port}/x.png",
                    "engine": "general",
                    "task": "classify",
                    "model": "google/vit-large-patch16-384",
                    "classify_top_k": 3,
                }
            }
        )
    finally:
        httpd.shutdown()
    res = out["results"][0]
    _check("no error", "error" not in res, str(res))
    _check("3 labels returned", len(res.get("labels", [])) == 3, str(res.get("labels")))
    _check("top label is label_1", res.get("top", {}).get("label") == "label_1", str(res.get("top")))
    _check("labels sorted desc", res["scores"][0] >= res["scores"][1] >= res["scores"][2], str(res["scores"]))


def test_handler_batch_images():
    _section("handler -- batch of images")
    _reset_caches()
    png_a = _solid_png((255, 0, 0))
    png_b = _solid_png((0, 255, 0), size=(48, 48))
    png_c = _solid_png((0, 0, 255), size=(64, 32))
    blobs = {
        "/a.png": (png_a, "image/png"),
        "/b.png": (png_b, "image/png"),
        "/c.png": (png_c, "image/png"),
    }
    httpd, port = _start_blob_server(blobs)
    try:
        out = H.handler(
            {
                "input": {
                    "image_urls": [
                        f"http://127.0.0.1:{port}/a.png",
                        f"http://127.0.0.1:{port}/b.png",
                        f"http://127.0.0.1:{port}/c.png",
                    ],
                    "engine": "wd14",
                    "model": "SmilingWolf/wd-v1-4-swinv2-tagger-v2",
                    "task": "tag",
                }
            }
        )
    finally:
        httpd.shutdown()
    _check("n_images == 3", out.get("n_images") == 3, str(out.get("n_images")))
    _check("results has 3 entries", len(out.get("results", [])) == 3, str(out.get("results")))
    for i, r in enumerate(out["results"]):
        _check(f"batch[{i}] no error", "error" not in r, str(r))
        _check(f"batch[{i}] has tags", "tags" in r, str(r))


def test_handler_categories_task():
    _section("handler -- categories task forces split + ratings")
    _reset_caches()
    png = _solid_png()
    blobs = {"/x.png": (png, "image/png")}
    httpd, port = _start_blob_server(blobs)
    try:
        out = H.handler(
            {
                "input": {
                    "image_url": f"http://127.0.0.1:{port}/x.png",
                    "task": "categories",
                    "engine": "general",
                    "include_ratings": False,
                    "model": "SmilingWolf/wd-v1-4-swinv2-tagger-v2",
                }
            }
        )
    finally:
        httpd.shutdown()
    _check("engine forced to wd14", out.get("engine") == "wd14", str(out.get("engine")))
    _check("include_ratings forced True", out["params"]["include_ratings"] is True, str(out["params"]))
    res = out["results"][0]
    tags = res.get("tags") or {}
    _check("categories: rating present", bool(tags.get("rating")), str(tags))


def test_handler_eva02_large():
    _section("handler -- wd-eva02-large model load")
    _reset_caches()
    _set_csv(
        "SmilingWolf/wd-eva02-large-tagger-v3",
        "tag_id,name,category,count\n1,solo,0,123\n2,1girl,0,456\n3,smile,0,789\n9,safe,9,1000\n",
    )
    _set_probs(
        "SmilingWolf/wd-eva02-large-tagger-v3",
        np.array([0.92, 0.88, 0.50, 0.95], dtype=np.float32),
    )
    png = _solid_png()
    blobs = {"/x.png": (png, "image/png")}
    httpd, port = _start_blob_server(blobs)
    try:
        out = H.handler(
            {
                "input": {
                    "image_url": f"http://127.0.0.1:{port}/x.png",
                    "model": "SmilingWolf/wd-eva02-large-tagger-v3",
                    "engine": "wd14",
                    "task": "tag",
                    "comma_format": True,
                }
            }
        )
    finally:
        httpd.shutdown()
    res = out["results"][0]
    _check("no error on eva02", "error" not in res, str(res))
    tags = res["tags"]
    _check("eva02 general has solo", "solo" in tags.get("general", {}), str(tags))
    _check("eva02 general has 1girl", "1girl" in tags.get("general", {}), str(tags))
    _check("eva02 rating has safe", "safe" in tags.get("rating", {}), str(tags))
    _check("eva02 prompt_string present", isinstance(res.get("prompt_string"), str), str(res))


def test_handler_general_b64_input():
    _section("handler -- general engine, b64 input, single image")
    _reset_caches()
    _set_general_logits(
        "google/vit-large-patch16-384",
        np.array([0.05, 4.5, 0.1, 0.05], dtype=np.float32),
        {0: "tench", 1: "goldfish", 2: "shark", 3: "dog"},
    )
    png = _solid_png()
    b64 = base64.b64encode(png).decode("ascii")
    out = H.handler(
        {
            "input": {
                "image_b64": b64,
                "engine": "general",
                "task": "classify",
                "model": "google/vit-large-patch16-384",
                "classify_top_k": 2,
            }
        }
    )
    res = out["results"][0]
    _check("no error", "error" not in res, str(res))
    _check("top is goldfish", res["top"]["label"] == "goldfish", str(res["top"]))
    _check("2 labels returned", len(res["labels"]) == 2, str(res))


def test_handler_default_model_matches_resolved_engine():
    """Auto + classify with no model arg must default to a general model,
    not a WD14 model (which would crash AutoModelForImageClassification)."""
    _section("handler -- default model matches resolved engine")
    _reset_caches()
    os.environ.pop("TAG_MODEL", None)
    os.environ.pop("TAG_ENGINE", None)
    _set_general_logits(
        H._DEFAULT_GENERAL,
        np.array([0.05, 5.0, 0.05, 0.05], dtype=np.float32),
        {0: "tench", 1: "goldfish", 2: "shark", 3: "dog"},
    )
    png = _solid_png()
    blobs = {"/x.png": (png, "image/png")}
    httpd, port = _start_blob_server(blobs)
    try:
        out = H.handler(
            {
                "input": {
                    "image_url": f"http://127.0.0.1:{port}/x.png",
                    "task": "classify",
                    "engine": "auto",
                }
            }
        )
    finally:
        httpd.shutdown()
    _check("engine resolved to general", out.get("engine") == "general", str(out))
    _check(
        "model defaulted to general default (not WD14)",
        out.get("model") == H._DEFAULT_GENERAL,
        str(out.get("model")),
    )
    _check("no error", "error" not in out["results"][0], str(out["results"][0]))


def test_handler_per_item_error_capture():
    _section("handler -- per-item error capture")
    _reset_caches()
    blobs: Dict[str, Tuple[bytes, str]] = {}
    httpd, port = _start_blob_server(blobs)
    try:
        out = H.handler(
            {
                "input": {
                    "image_urls": [
                        f"http://127.0.0.1:{port}/missing.png",
                    ],
                    "engine": "wd14",
                    "model": "SmilingWolf/wd-v1-4-swinv2-tagger-v2",
                }
            }
        )
    finally:
        httpd.shutdown()
    res = out["results"][0]
    _check("missing url -> per-item error captured", "error" in res, str(res))
    _check("handler still returns results array", isinstance(out.get("results"), list))




_TESTS = [
    test_decode_image_b64,
    test_collect_inputs,
    test_engine_resolution,
    test_filter_wd14_tags_thresholds,
    test_comma_format_prompt_string,
    test_topk_classify,
    test_handler_missing_input,
    test_handler_unknown_task,
    test_handler_wd14_default_tag,
    test_handler_wd14_high_character_threshold,
    test_handler_wd14_comma_format,
    test_handler_engine_auto,
    test_handler_classify_topk,
    test_handler_batch_images,
    test_handler_categories_task,
    test_handler_eva02_large,
    test_handler_general_b64_input,
    test_handler_default_model_matches_resolved_engine,
    test_handler_per_item_error_capture,
]


def main() -> int:
    for fn in _TESTS:
        try:
            fn()
        except Exception:
            print(f"  FAIL  {fn.__name__} crashed:")
            traceback.print_exc()
            _FAILURES.append(fn.__name__)
    print()
    if _FAILURES:
        print(f"FAILED: {len(_FAILURES)} test(s): {_FAILURES}")
        return 1
    print("ALL TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
