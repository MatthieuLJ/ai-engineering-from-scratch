# Build a Complete Vision Pipeline — Capstone

> A production vision system is a chain of models and rules stitched with data contracts. The pieces are already in this phase; the capstone wires them together end-to-end.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 4 Lessons [01](../../01-image-fundamentals/docs/en.md)–[15](../../15-real-time-edge/docs/en.md)
**Time:** ~120 minutes

## Learning Objectives

- Design a production vision pipeline that detects objects, classifies them, and emits structured JSON — with every failure path handled
- Plug a detector (Mask R-CNN or YOLO), a classifier (ConvNeXt-Tiny), and a data contract (Pydantic) into one service
- Benchmark the end-to-end pipeline and identify the first bottleneck (usually preprocessing, then the detector)
- Ship a minimal FastAPI service that accepts an image upload, runs the pipeline, and returns detections with classifications

## The Problem

Individual vision models are useful; vision products are chains of them. A retail shelf audit is a detector plus a product classifier plus a price-OCR pipeline. Autonomous driving is a 2D detector plus a 3D detector plus a segmenter plus a tracker plus a planner. A medical pre-screen is a segmenter plus a region classifier plus a clinician UI.

Wiring those chains is the part that separates a ML prototype from a product. Every interface between models is a new place for bugs. Every coordinate transform, every normalisation, every mask resize is a silent-failure candidate. A pipeline is as strong as its weakest interface.

This capstone sets up the minimum viable pipeline: detection + classification + structured output + a serving layer. Everything else in Phase 4 slots into this skeleton: swap Mask R-CNN for YOLOv8, add an OCR head, add a segmentation branch, add a tracker. The architecture is stable; the pieces are pluggable.

## The Concept

### The pipeline and data contracts

Every production vision service is a seven-stage chain (see the interactive diagram below): decode/preprocess → detector → crop/resize → classifier → aggregate → Pydantic validation → JSON response. The two model stages dominate GPU time, while the five boundary stages are where silent integration bugs live.

Typing every model boundary with Pydantic turns silent failures into loud ones—for example, adding a `@field_validator` on `Detection.box` that checks `x2 > x1` and `y2 > y1` catches `(cx, cy, w, h)` vs `(x1, y1, x2, y2)` mix-ups immediately at the boundary.

### Where latency goes

A typical **33.3 ms (30 fps) GPU budget** breaks down roughly as:
- **Decode + preprocess (CPU):** ~3–5 ms (JPEG decode, colour conversion, resize).
- **Detector (GPU):** ~18–22 ms (70–90% of GPU time).
- **Crop + batched classifier (GPU):** ~4–6 ms.
- **Postprocess + JSON (CPU):** ~1–2 ms (NMS, RLE encode, serialization).

Knowing this distribution turns optimisation into a prioritised list instead of guesswork.

### Failure modes

- **Empty detections** — return empty list, do not crash. Log.
- **Out-of-bounds boxes** — clamp to image size before cropping.
- **Tiny crops** — skip classification for boxes smaller than the classifier's minimum input.
- **Corrupt upload** — 400 response with a specific error code, not 500.
- **Model load failure** — fail at service startup, not at first request.

A production pipeline handles each of these without writing generic `try/except` that hides the failure. Every failure gets a named code and a response.

### Batching

A production service serves multiple clients. Batching detections and classifications across requests multiplies throughput. The trade-off: extra latency from waiting for a batch to fill. Typical setup: collect requests for up to 20ms, batch together, process, distribute responses. `torchserve` and `triton` do this natively; small services with predictable load roll their own micro-batcher.

```figure
v4-vision-pipeline
```

## Build It

The complete offline runnable capstone—with `StubDetector`, `StubClassifier`, `VisionPipeline`, and GPU-synchronised per-stage benchmarking—lives in [`code/main.py`](../code/main.py). Below are the validated data contracts, the production crop/normalisation logic, and a FastAPI serving wrapper.

### Step 1: Data contracts (with box-order validation)

```python
from pydantic import BaseModel, Field, field_validator
from typing import List, Optional, Tuple

class Detection(BaseModel):
    box: Tuple[float, float, float, float]
    score: float = Field(ge=0, le=1)
    class_id: int = Field(ge=0)
    mask_rle: Optional[str] = None

    @field_validator("box")
    @classmethod
    def check_xyxy(cls, b):
        x1, y1, x2, y2 = b
        if x2 < x1 or y2 < y1:
            raise ValueError(f"Expected (x1, y1, x2, y2) with x2>=x1, y2>=y1, got {b}")
        return b

class Classification(BaseModel):
    detection_index: int
    class_id: int
    class_name: str
    score: float = Field(ge=0, le=1)

class PipelineResult(BaseModel):
    image_id: str
    detections: List[Detection]
    classifications: List[Classification]
    inference_ms: float
```

### Step 2: Crop clamping and ImageNet normalisation

In [`code/main.py`](../code/main.py), `VisionPipeline.run()` clamps every box coordinate cleanly to `[0, W]` / `[0, H]` (preventing inverted boxes when `x1 > W`), skips tiny boxes below `min_crop`, resizes each crop, and applies ImageNet mean/std normalisation before feeding an ImageNet-pretrained classifier like `convnext_tiny`:

```python
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

# Inside VisionPipeline.run():
H, W = tensor.shape[-2:]
x1, y1 = max(0, min(W, int(box[0]))), max(0, min(H, int(box[1])))
x2, y2 = max(x1, min(W, int(box[2]))), max(y1, min(H, int(box[3])))
if (x2 - x1) >= self.min_crop and (y2 - y1) >= self.min_crop:
    crop = F.interpolate(tensor[:, y1:y2, x1:x2].unsqueeze(0), size=(224, 224),
                         mode="bilinear", align_corners=False)
    crop = (crop - IMAGENET_MEAN.to(self.device)) / IMAGENET_STD.to(self.device)
    crops.append(crop[0])
```

When benchmarking on GPU/MPS (as [`code/main.py`](../code/main.py) does), always call `torch.cuda.synchronize()` / `torch.mps.synchronize()` between stage timers (matching [Lesson 04.15](../../15-real-time-edge/docs/en.md)).

### Step 3: FastAPI service (with modern `lifespan`)

Swap `StubDetector`/`StubClassifier` for `maskrcnn_resnet50_fpn_v2(weights="DEFAULT")` + `convnext_tiny(weights="DEFAULT")` inside FastAPI's `lifespan` context manager (which replaced the deprecated `@app.on_event("startup")`):

```python
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, HTTPException
from io import BytesIO
from PIL import Image
import torch
from torchvision.models import convnext_tiny
from torchvision.models.detection import maskrcnn_resnet50_fpn_v2

pipe = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipe
    device = "cuda" if torch.cuda.is_available() else "cpu"
    det = maskrcnn_resnet50_fpn_v2(weights="DEFAULT").to(device).eval()
    cls = convnext_tiny(weights="DEFAULT").to(device).eval()
    pipe = VisionPipeline(det, cls, device=device)  # load once at startup
    yield

app = FastAPI(lifespan=lifespan)

@app.post("/detect")
async def detect_endpoint(file: UploadFile):
    if file.content_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise HTTPException(status_code=400, detail="unsupported image type")
    try:
        img = Image.open(BytesIO(await file.read())).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="cannot decode image")
    return pipe.run(img, image_id=file.filename or "upload").model_dump()
```

### What You Should See

Running `python3 code/main.py` executes the offline stub pipeline and prints per-stage p50/p95 timings:

```text
PipelineResult: detections=3  classifications=3  inference_ms=4.82
preprocess    p50=   0.4 ms  p95=   0.7 ms
detect        p50=   2.1 ms  p95=   2.8 ms
classify      p50=   1.6 ms  p95=   2.2 ms
total         p50=   4.3 ms  p95=   5.4 ms
```

With full `maskrcnn_resnet50_fpn_v2` + `convnext_tiny`, typical latency on CPU is ~350–550 ms (detect 300–500 ms); on GPU, detect drops to ~20–40 ms so preprocess and classify become a much larger share.

## Use It

Production templates converge to the same structure, plus:

- **Model versioning** — always log the model name and weights hash in the response.
- **Per-request trace IDs** — log every stage timing for every request so you can correlate slow responses with stages.
- **Fallback path** — if the classifier times out, return detections without classifications rather than failing the whole request.
- **Safety filters** — NSFW / PII filters run after classification, before the response leaves the service.
- **Batch endpoint** — a `/detect_batch` accepting a list of image URLs for bulk processing.

For production serving, `torchserve`, `Triton Inference Server`, and `BentoML` handle batching, versioning, metrics, and health checks out of the box. Running `FastAPI` directly is fine for prototypes and small-scale products.

## Ship It

This lesson produces:

- `outputs/prompt-vision-service-shape-reviewer.md` — a prompt that reviews a vision service's code for contract/response shape violations and names the first breaking bug.
- `outputs/skill-pipeline-budget-planner.md` — a skill that, given target latency and throughput, assigns a time budget to every pipeline stage and flags which stage will miss its budget first.
- Runnable offline pipeline & stage benchmark in [`code/main.py`](../code/main.py).

## Exercises

1. **(Easy)** Run the pipeline on 10 images from any open dataset. Report the average time per stage and the distribution of detection counts per image.
2. **(Medium)** Add a mask output field to `Detection` and encode it as RLE. Verify the JSON stays under 1MB even for a 10-object image.
3. **(Hard)** Add a micro-batcher in front of the classifier: collect crops for up to 10 ms, classify them all in one GPU call, return results per request. Measure the throughput gain at 5 concurrent requests per second and the latency added.

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Pipeline | "The system" | An ordered chain of preprocessing, inference, and postprocessing steps with a typed interface between each pair |
| Data contract | "The schema" | Pydantic / dataclass definitions that every stage input and output conforms to; catches integration bugs at the boundary |
| Preprocessing | "Before the model" | Decoding, colour conversion, resizing, normalising; usually the biggest CPU time sink |
| Postprocessing | "After the model" | NMS, mask resize, threshold, RLE encode; cheap on GPU, expensive on CPU |
| Microbatcher | "Collect then forward" | Aggregator that waits a fixed window for multiple requests, runs a single batched forward pass |
| Trace ID | "Request id" | Per-request identifier logged at every stage so slow requests can be traced end-to-end |
| Failure code | "Named error" | Specific error code per failure class instead of generic 500; enables client retry logic |
| Health check | "Readiness probe" | Cheap endpoint that reports whether the service can answer; loadbalancers rely on this |

## Further Reading

- [Full Stack Deep Learning — Deploying Models](https://fullstackdeeplearning.com/course/2022/lecture-5-deployment/) — the canonical overview of production ML deployment
- [BentoML docs](https://docs.bentoml.com) — serving framework with batching, versioning, and metrics
- [torchserve docs](https://pytorch.org/serve/) — PyTorch's official serving library
- [NVIDIA Triton Inference Server](https://developer.nvidia.com/triton-inference-server) — high-throughput serving with batching and multi-model support
