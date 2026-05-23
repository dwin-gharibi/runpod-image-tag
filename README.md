# Runpod Image Tag (WD14 Anime + General ImageNet)

A single serverless endpoint that auto-tags or classifies images using two
engine families:

- **WD14** — SmilingWolf's booru taggers (ONNX). Produces hundreds of
  fine-grained tags per image, split into `general`, `character`, and
  `rating` buckets. Ideal for **Stable Diffusion captioning**, LoRA
  training, dataset preparation, or anime/illustration tagging.
- **General** — Hugging Face `AutoModelForImageClassification`
  (ViT-Large, BEiT, ConvNeXtV2, EVA02, etc.) trained on ImageNet-21k /
  1k. Returns top-K labels with softmax scores. Ideal for **real-world
  photo classification**, content moderation triage, or quick
  object/scene labeling.

The same handler ships both — pick the engine via the `engine` flag or
the `TAG_ENGINE` env var.

---

## Engines and models

| Engine    | Model (example)                                              | Best for                          |
|-----------|--------------------------------------------------------------|-----------------------------------|
| `wd14`    | `SmilingWolf/wd-v1-4-swinv2-tagger-v2`                       | Default anime/booru tagger        |
| `wd14`    | `SmilingWolf/wd-eva02-large-tagger-v3`                       | Highest-quality anime tagger      |
| `wd14`    | `SmilingWolf/wd-v1-4-convnext-tagger-v2`                     | Faster ConvNeXt variant           |
| `wd14`    | `SmilingWolf/wd-v1-4-vit-tagger-v2`                          | ViT-based WD14 variant            |
| `general` | `google/vit-large-patch16-384`                               | ImageNet-21k ViT-L                |
| `general` | `microsoft/beit-large-patch16-512`                           | BEiT large 512                    |
| `general` | `facebook/convnextv2-large-22k-384`                          | ConvNeXtV2 22k                    |
| `general` | `timm/eva02_large_patch14_448.mim_m38m_ft_in22k_in1k`        | EVA02 ImageNet                    |

`engine: "auto"` infers the engine from the model name (SmilingWolf / wd*
=> wd14, otherwise general) or, when no model is given, from the task
(`tag`/`categories` => wd14, `classify` => general).

---

## WD14 category encoding

The SmilingWolf `selected_tags.csv` annotates every tag with a numeric
`category` column (booru convention):

| Category id | Bucket       | Notes                                          |
|-------------|--------------|------------------------------------------------|
| 0           | `general`    | Descriptive tags (hair, clothing, pose, ...)   |
| 1           | `artist`     | Artist tags (rarely fired by the model)        |
| 3           | `copyright`  | Series / franchise tags                        |
| 4           | `character`  | Specific character names (e.g. `hatsune_miku`) |
| 9           | `rating`     | `general`, `sensitive`, `questionable`, ...    |

The handler applies different thresholds to each bucket: `general` and
`copyright`/`artist` use `general_threshold` (default 0.35), `character`
uses `character_threshold` (default 0.85), and `rating` is always
included unless `include_ratings: false` is set.

---

## Tasks

| Task          | Engine (auto)      | Output                                                                  |
|---------------|--------------------|-------------------------------------------------------------------------|
| `tag`         | wd14               | `tags` dict (general/character/rating); optional `prompt_string`        |
| `classify`    | general            | `labels`, `scores`, `top` (top-K by softmax)                            |
| `categories`  | wd14 (forced)      | Full per-bucket split (forces `include_ratings=true`)                   |

---

## Input schema

All shapes accept a single image or a batch.

| Field             | Type                              | Notes                                           |
|-------------------|-----------------------------------|-------------------------------------------------|
| `image_url`       | string                            | Single public image URL                         |
| `image_urls`      | list of strings                   | Batch of public URLs                            |
| `image_b64`       | string                            | base64 or `data:image/...;base64,...` URI       |
| `images`          | list of `{type,data}` or strings  | Mixed batch; strings auto-detected url vs b64   |
| `task`            | `tag` \| `classify` \| `categories` | Default `tag`                                 |
| `engine`          | `wd14` \| `general` \| `auto`     | Default `auto` (env: `TAG_ENGINE`)              |
| `model`           | string                            | HF repo id; defaults from env `TAG_MODEL`       |
| `general_threshold` | float                           | 0.35 default — gate for `general` bucket        |
| `character_threshold` | float                         | 0.85 default — gate for `character` bucket      |
| `rating_threshold` | float                            | Optional gate for `rating` bucket               |
| `include_ratings` | bool                              | `true` default — include rating tags            |
| `classify_top_k`  | int                               | 10 default — top-K for `classify`               |
| `comma_format`    | bool                              | `false` default — also produce `prompt_string`  |
| `prompt_buckets`  | list of strings                   | Default `["general","character"]` for prompts   |
| `device`          | `cuda` / `cpu` / `cuda:0` / ...   | General engine only                             |

### Output (WD14 tag/categories)

```jsonc
{
  "task": "tag",
  "engine": "wd14",
  "model": "SmilingWolf/wd-v1-4-swinv2-tagger-v2",
  "n_images": 1,
  "params": { "general_threshold": 0.35, "character_threshold": 0.85, ... },
  "results": [
    {
      "input": {"kind": "image_url", "url": "...", "index": 0},
      "image_size": [1024, 1024],
      "tags": {
        "general": {"1girl": 0.99, "long_hair": 0.95, "smile": 0.87, ...},
        "character": {"hatsune_miku": 0.93},
        "rating": {"sensitive": 0.62, "general": 0.34}
      },
      "prompt_string": "1girl, long hair, smile, hatsune miku"   // only if comma_format=true
    }
  ]
}
```

### Output (general classify)

```jsonc
{
  "task": "classify",
  "engine": "general",
  "model": "google/vit-large-patch16-384",
  "device": "cuda",
  "results": [
    {
      "input": {"kind": "image_url", "url": "https://.../bus.jpg", "index": 0},
      "image_size": [810, 1080],
      "labels": ["minibus", "passenger car", "trolleybus", ...],
      "scores":  [0.612, 0.183, 0.087, ...],
      "top": {"label": "minibus", "score": 0.612}
    }
  ]
}
```

---

## Example payloads

### 1. WD14 default anime tag

```json
{
  "input": {
    "image_url": "https://example.com/anime.png",
    "engine": "wd14",
    "task": "tag"
  }
}
```

### 2. SD prompt-string output (compact comma-separated)

```json
{
  "input": {
    "image_url": "https://example.com/anime.png",
    "engine": "wd14",
    "task": "tag",
    "comma_format": true,
    "include_ratings": false,
    "general_threshold": 0.4,
    "character_threshold": 0.85
  }
}
```

Returns `prompt_string`: `"1girl, blue hair, looking at viewer, hatsune miku"`.
Drop directly into a Stable Diffusion / LoRA caption file.

### 3. General-photo classification

```json
{
  "input": {
    "image_url": "https://ultralytics.com/images/bus.jpg",
    "engine": "general",
    "task": "classify",
    "model": "google/vit-large-patch16-384",
    "classify_top_k": 5
  }
}
```

### 4. Batch images (mixed kinds)

```json
{
  "input": {
    "images": [
      "https://example.com/a.png",
      {"type": "url", "data": "https://example.com/b.png"},
      {"type": "b64", "data": "iVBORw0KGgo..."}
    ],
    "engine": "wd14",
    "task": "tag",
    "comma_format": true
  }
}
```

### 5. Custom thresholds + character override

```json
{
  "input": {
    "image_url": "https://example.com/anime.png",
    "engine": "wd14",
    "general_threshold": 0.5,
    "character_threshold": 0.95,
    "rating_threshold": 0.7,
    "include_ratings": true
  }
}
```

### 6. EVA02 large (best WD14 quality)

```json
{
  "input": {
    "image_url": "https://example.com/anime.png",
    "engine": "wd14",
    "model": "SmilingWolf/wd-eva02-large-tagger-v3",
    "task": "tag",
    "comma_format": true
  }
}
```

### 7. Categories task (full per-bucket breakdown)

```json
{
  "input": {
    "image_url": "https://example.com/anime.png",
    "task": "categories",
    "model": "SmilingWolf/wd-v1-4-swinv2-tagger-v2"
  }
}
```

Always returns the full split (`general` + `character` + `rating`),
regardless of `include_ratings`.

---

## Tips for Stable Diffusion / LoRA captioning

- Use `comma_format: true` to get a ready-to-paste prompt-style string.
- Set `include_ratings: false` for clean training captions.
- Try `general_threshold: 0.35` (looser, more tags) or `0.5` (stricter,
  cleaner) depending on caption verbosity preference.
- The default `character_threshold` of `0.85` keeps character names from
  being mis-fired on lookalikes — raise to `0.95` for strict character
  attribution, lower to `0.6` for fan-art exploration.
- `SmilingWolf/wd-eva02-large-tagger-v3` is the strongest WD14 model
  currently — preferred for training pipelines where quality matters
  more than throughput.
- For Danbooru-style underscore tags (no space replacement), iterate the
  returned `tags` dict directly instead of using `prompt_string`.

---

## Local testing

```bash
python3 test_handler.py
```

The tests inject mocks for `onnxruntime`, `huggingface_hub`,
`transformers`, `torch`, `timm`, and `pandas`, so they run on CPU
without downloading any model weights.

---

## Deployment

This repo is RunPod-Hub ready. The provided `.runpod/hub.json` declares
five presets (default WD14 SwinV2, EVA02 Large, ConvNeXt, ViT
Imagenet-21k, ConvNeXtV2). Push the repo, point Hub at it, and pick a
preset on deploy.

```bash
docker build -t runpod-image-tag .
docker run --gpus all -p 8000:8000 runpod-image-tag
```

Environment variables:

- `TAG_MODEL` (default `SmilingWolf/wd-v1-4-swinv2-tagger-v2`)
- `TAG_ENGINE` (default `wd14`)
- `HF_HOME` (default `/root/.cache/huggingface`)

The first invocation per model downloads weights into `HF_HOME` and
caches the loaded session/model — subsequent calls reuse the cache.

---

## Licenses

- WD14 model weights — released under the model's stated license on
  the SmilingWolf Hugging Face repo (typically Apache 2.0 / MIT).
  Verify the specific repo before redistributing.
- General classifier weights — each model has its own license; refer to
  the upstream Hugging Face repo (e.g. ViT/BEiT/ConvNeXtV2/EVA02).
- This handler code — MIT.
