# Multi-Object Tracking & Video Memory

> Tracking is detection plus association. Detect every frame. Match this frame's detections to last frame's tracks by ID.

**Type:** Build
**Languages:** Python, Rust
**Prerequisites:** [Phase 4 Lesson 06](../../06-object-detection-yolo/docs/en.md) (YOLO Detection), [Phase 4 Lesson 08](../../08-instance-segmentation-mask-rcnn/docs/en.md) (Mask R-CNN), [Phase 4 Lesson 24](../../24-sam3-open-vocab-segmentation/docs/en.md) (SAM 3)
**Time:** ~60 minutes

## Learning Objectives

- Distinguish tracking-by-detection from query-based tracking and name the algorithm families (SORT, DeepSORT, ByteTrack, BoT-SORT, SAM 2 memory tracker, SAM 3.1 Object Multiplex)
- Implement IoU + Hungarian assignment from scratch for classic tracking-by-detection
- Explain SAM 2's memory bank and why it handles occlusion better than IoU-based association
- Read the three tracking metrics (MOTA, IDF1, HOTA) and pick which one matters for a given use case

## The Problem

A detector tells you where the objects are in a single frame. A tracker tells you which detection in frame `t` is the same object as a detection in frame `t-1`. Without that, you cannot count objects crossing a line, follow a ball through an occlusion, or know "car #4 has been in the lane for 8 seconds."

Tracking is essential to every video-facing product: sports analytics, surveillance, autonomous driving, medical video analysis, wildlife monitoring, wordmark counting. The core building blocks are shared: a per-frame detector, a motion model (Kalman filter or something richer), an association step (Hungarian algorithm on IoU / cosine / learned features), and a track lifecycle (birth, update, death).

2026 brought two new patterns: **SAM 2 memory-based tracking** (feature-memory instead of motion-model association) and **SAM 3.1 Object Multiplex** (shared memory for many instances of the same concept). This lesson walks the classical stack first, then the memory-based approach.

## The Concept

### Tracking-by-detection

```mermaid
flowchart LR
    F1["Frame t"] --> DET["Detector"] --> D1["Detections at t"]
    PREV["Tracks up to t-1"] --> PREDICT["Motion predict<br/>(Kalman)"]
    PREDICT --> PRED["Predicted tracks at t"]
    D1 --> ASSOC["Hungarian assignment<br/>(IoU / cosine / motion)"]
    PRED --> ASSOC
    ASSOC --> UPDATE["Update matched tracks"]
    ASSOC --> NEW["Birth new tracks"]
    ASSOC --> DEAD["Age unmatched tracks; delete after N"]
    UPDATE --> NEXT["Tracks at t"]
    NEW --> NEXT
    DEAD --> NEXT

    style DET fill:#dbeafe,stroke:#2563eb
    style ASSOC fill:#fef3c7,stroke:#d97706
    style NEXT fill:#dcfce7,stroke:#16a34a
```

Every tracker you will encounter in 2026 is a variation on this loop. The differences:

- **SORT** (2016): Kalman filter + IoU Hungarian. Simple, fast, no appearance model.
- **DeepSORT** (2017): SORT + a CNN-based appearance feature per track (ReID embedding). Handles crossings better.
- **ByteTrack** (2021): associates low-confidence detections as a second stage; no appearance features needed but top performer on MOT17.
- **BoT-SORT** (2022): Byte + camera motion compensation + ReID.
- **StrongSORT / OC-SORT** — ByteTrack descendants with better motion and appearance.

### Kalman filter in one paragraph

A Kalman filter maintains a per-track state `(x, y, w, h, dx, dy, dw, dh)` with a covariance. At each frame, **predict** the state using a constant-velocity model, then **update** with the matched detection. The update trusts the detection more when the predict uncertainty is high. This gives smooth trajectories and the ability to continue a track through a short occlusion (1-5 frames).

Every classical tracker uses a Kalman filter in the motion-prediction step.

### The Hungarian algorithm

Given an `M × N` cost matrix (`tracks × detections`, where cost is `1 - IoU` or negative cosine similarity), find the one-to-one assignment that minimises total cost. Rectangular Jonker–Volgenant / Hungarian runs in $O(\min(M, N)^2 \max(M, N))$ — fast up to ~1,000 tracks via `scipy.optimize.linear_sum_assignment`.

**2×2 hand trace (why Hungarian beats greedy):** suppose IoU between `(T1, T2)` and `(D1, D2)` is `[[0.80, 0.70], [0.75, 0.10]]` → cost `1 - IoU = [[0.20, 0.30], [0.25, 0.90]]`.
- **Greedy** grabs `T1→D1` (`0.20`), forcing `T2→D2` (`0.90`) — total cost `1.10` (`T2` loses its match!).
- **Hungarian** picks `T1→D2` (`0.30`) and `T2→D1` (`0.25`) — total cost `0.55`, keeping both tracks alive.

### ByteTrack's key idea

Standard trackers drop low-confidence detections (< 0.5). ByteTrack keeps them around as **second-stage candidates**: after matching tracks to high-confidence detections, unmatched tracks try to match low-confidence detections with a slightly looser IoU threshold. Recovers short occlusions, ID switches near crowds.

### SAM 2 memory-based tracking

SAM 2 handles video by keeping a **memory bank** of per-instance spatio-temporal features. Given a prompt (click, box, or mask) on one frame, it encodes the instance into memory. On subsequent frames, the memory is cross-attended against the new frame's features, and the decoder produces a mask for the same instance in the new frame.

No Kalman filter, no Hungarian assignment. The association is implicit in the memory-attention operation.

Pros:
- Robust to large occlusions (memory carries instance identity across many frames).
- Open-vocabulary when combined with SAM 3's text prompts.
- Works without a separate motion model.

Cons:
- Slower than ByteTrack for many-object tracking.
- Memory bank grows; limits the context window.

### SAM 3.1 Object Multiplex

As introduced in [Lesson 04.24](../../24-sam3-open-vocab-segmentation/docs/en.md), Object Multiplex collapses per-instance memory banks into one shared memory with per-instance query tokens so multi-object crowd tracking scales sub-linearly in instance count.

### Three metrics to know

- **MOTA (Multi-Object Tracking Accuracy)** — 1 - (FN + FP + ID switches) / GT. Weighted by error type; a single metric that conflates detection and association failures.
- **IDF1 (ID F1)** — harmonic mean of ID precision and recall. Focuses specifically on how well each ground-truth track keeps its ID over time. Better than MOTA for ID-switch-sensitive tasks.
- **HOTA (Higher Order Tracking Accuracy)** — decomposes into detection accuracy (DetA) and association accuracy (AssA). The community standard since 2020; most comprehensive.

For surveillance (who is who): IDF1 is what you report. For sports analytics (counting passes): HOTA. For general academic comparison: HOTA.

```figure
cv3-track-assoc
```

## Build It

The complete runnable tracker—reusing `bbox_iou` from [Lesson 04.06](../../06-object-detection-yolo/docs/en.md), `Track`, `SimpleTracker`, `synthetic_frames(drop_prob=...)` returning `(frames, gt)`, and `count_id_switches`—lives in [`code/main.py`](../code/main.py), with a zero-dependency Rust port (including a full Hungarian solver) in [`code/main.rs`](../code/main.rs). Below is the core association loop.

### Step 1: Minimal SORT-style tracker

Omitting the Kalman predict step for clarity (Exercise 2 adds it), each frame builds the `1 - IoU` cost matrix, masks pairs below `iou_threshold`, solves bipartite assignment with `linear_sum_assignment`, births unmatched detections, and ages out stale tracks:

```python
import numpy as np
from scipy.optimize import linear_sum_assignment

class SimpleTracker:
    def __init__(self, iou_threshold=0.3, max_age=5):
        self.tracks, self.next_id = [], 1
        self.iou_threshold, self.max_age = iou_threshold, max_age

    def step(self, detections, frame):
        det_boxes = np.array(detections) if len(detections) else np.empty((0, 4))
        matched_det = set()
        if self.tracks and len(det_boxes):
            track_boxes = np.array([t.bbox for t in self.tracks])
            iou = bbox_iou(track_boxes, det_boxes)
            cost = np.where(iou >= self.iou_threshold, 1.0 - iou, 1e6)
            for r, c in zip(*linear_sum_assignment(cost)):
                if cost[r, c] < 1.0:
                    self.tracks[r].update(det_boxes[c], frame)
                    matched_det.add(c)
        for i, d in enumerate(det_boxes):
            if i not in matched_det:
                self.tracks.append(Track(self.next_id, d, frame))
                self.next_id += 1
        self.tracks = [t for t in self.tracks if frame - t.last_frame <= self.max_age]
        return [(t.id, t.bbox) for t in self.tracks]
```

### What You Should See

Running `python3 code/main.py` (or `rustc -O code/main.rs -o tracker && ./tracker`) tests `SimpleTracker` on 3 moving objects with clean detections (`drop_prob=0.0`) vs 20% missed detections (`drop_prob=0.2`) and reports `count_id_switches(tracks_per_frame, gt_per_frame)`:

```text
clean sequence (drop_prob=0.0):  frames=30  id_switches=0
noisy sequence (drop_prob=0.2):  frames=30  id_switches=2
```

Notice how adding even a 20% detection drop rate introduces ID switches when there is no Kalman motion predictor to bridge missed frames.

## Use It

Production trackers in 2026:

- `ultralytics` — YOLOv8 + ByteTrack / BoT-SORT built-in. `results = model.track(source, tracker="bytetrack.yaml")`. The default.
- `supervision` (Roboflow) — ByteTrack wrappers plus annotation utilities.
- SAM 2 / SAM 3.1 — memory-based video propagation via `Sam2VideoModel` / Meta's `sam2` video predictor.
- Custom stack: detector (YOLOv8 / RT-DETR) + `sort-tracker` / `OC-SORT` / `StrongSORT`.

Picking:

- Pedestrians / cars / boxes at 30+ fps: **ByteTrack with ultralytics**.
- Many instances of one class in a crowd: **SAM 3.1 Object Multiplex**.
- Heavy occlusions with identifiable appearance: **DeepSORT / StrongSORT** (ReID features).
- Sports / complex interactions: **BoT-SORT** or learned trackers (MOTRv3).

## Ship It

This lesson produces:

- `outputs/prompt-tracker-picker.md` — picks SORT / ByteTrack / BoT-SORT / SAM 2 / SAM 3.1 given scene type, occlusion patterns, and latency budget.
- `outputs/skill-mot-evaluator.md` — writes a complete evaluation harness for MOTA / IDF1 / HOTA against ground-truth tracks.
- Runnable implementations in [`code/main.py`](../code/main.py) and [`code/main.rs`](../code/main.rs).

## Exercises

1. **(Easy)** Run the synthetic tracker above with 3, 10, and 30 objects. Report ID-switch count in each case. Identify where the simple IoU-only association starts to fail.
2. **(Medium)** Add a constant-velocity Kalman predict step before association. Show that short (2-3 frame) occlusions no longer cause ID switches.
3. **(Hard)** Integrate SAM 2's memory-based tracker (via `transformers`) as an alternative tracker backend. Run both SimpleTracker and SAM 2 on a 30-second clip of a crowd and compare ID-switch counts, manually labelling ground-truth IDs for 5 salient people.

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Tracking-by-detection | "Detect then associate" | Per-frame detector + Hungarian assignment on IoU / appearance |
| Kalman filter | "Motion predict" | Linear dynamics + covariance for smooth track predictions and occlusion handling |
| Hungarian algorithm | "Optimal assignment" | Solves the minimum-cost bipartite matching problem; `scipy.optimize.linear_sum_assignment` |
| ByteTrack | "Low-confidence second pass" | Re-match unmatched tracks to low-confidence detections to recover short occlusions |
| DeepSORT | "SORT + appearance" | Adds a ReID feature for cross-frame matching; better for ID preservation |
| Memory bank | "SAM 2 trick" | Per-instance spatio-temporal features stored across frames; cross-attention replaces explicit association |
| Object Multiplex | "SAM 3.1 shared memory" | Single shared memory with per-instance queries for fast many-object tracking |
| HOTA | "Modern tracking metric" | Decomposes into detection and association accuracy; community standard |

## Further Reading

- [SORT (Bewley et al., 2016)](https://arxiv.org/abs/1602.00763) — the minimal tracking-by-detection paper
- [DeepSORT (Wojke et al., 2017)](https://arxiv.org/abs/1703.07402) — adds appearance feature
- [ByteTrack (Zhang et al., 2022)](https://arxiv.org/abs/2110.06864) — low-confidence second pass
- [BoT-SORT (Aharon et al., 2022)](https://arxiv.org/abs/2206.14651) — camera motion compensation
- [HOTA (Luiten et al., 2020)](https://arxiv.org/abs/2009.07736) — decomposed tracking metric
- [SAM 2 video segmentation (Meta, 2024)](https://ai.meta.com/sam2/) — memory-based tracker
- [SAM 3.1 Object Multiplex (Meta, March 2026)](https://ai.meta.com/blog/segment-anything-model-3/)
