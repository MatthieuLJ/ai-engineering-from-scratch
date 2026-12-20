# Phase 4: Computer Vision

> From pixels to understanding across image, video, and 3D.

## Start this phase on GitHub

**Prerequisites:** [Phase 1 Lesson 12 (Tensor Operations)](../01-math-foundations/12-tensor-operations/docs/en.md) and [Phase 3 Lesson 11 (Introduction to PyTorch)](../03-deep-learning-core/11-intro-to-pytorch/docs/en.md). The first two demos need only NumPy.

## Phase 4 Roadmap

| Arc | Lessons | What you build |
|-----|---------|----------------|
| **1. Vision Foundations** | [01 Image Fundamentals](01-image-fundamentals/) – [05 Transfer Learning](05-transfer-learning/) | Pixels/layouts, convolutions (`im2col`), LeNet-to-ResNet, classification pipelines, and fine-tuning |
| **2. Detection & Segmentation** | [06 YOLO](06-object-detection-yolo/) – [08 Mask R-CNN](08-instance-segmentation-mask-rcnn/), [24 SAM 3](24-sam3-open-vocab-segmentation/) | Anchors/IoU/NMS, U-Net + Dice, RoIAlign + Mask R-CNN, and open-vocab concept segmentation |
| **3. Generation & 3D** | [09 GANs](09-image-generation-gans/) – [11 Stable Diffusion](11-stable-diffusion/), [13 NeRF](13-3d-vision-nerf/), [22 3DGS](22-3d-gaussian-splatting/) – [23 DiT](23-diffusion-transformers-rectified-flow/), [28 World Models](28-world-models-video-diffusion/) | DCGAN, DDPM/DDIM, latent diffusion, PointNet/NeRF, 3D Gaussian Splatting, DiT + rectified flow, and video world models |
| **4. Modern & Production Vision** | [12 Video](12-video-understanding/), [14 ViT](14-vision-transformers/) – [21 Pose](21-keypoint-pose/), [25 VLMs](25-vision-language-models/) – [27 Tracking](27-multi-object-tracking/) | Temporal modeling, ViT, edge quantization/ONNX, capstone service, SSL/CLIP/OCR/retrieval/pose, VLMs, monocular depth, and MOT |

Lessons 01–02 include Julia ports (`code/main.jl`), and Lessons 15 and 27 include zero-dependency Rust ports (`code/main.rs`).

**First lesson:** [Image Fundamentals](01-image-fundamentals/)

Run this command from the repository root:

```bash
python3 phases/04-computer-vision/01-image-fundamentals/code/main.py
```

Keep the command, exit code, HWC and CHW shapes, normalized channel statistics,
round-trip pixel difference, and interpolation roughness. The demo generates a
deterministic synthetic image and does not use the network.

**Next action:** Explain which axis changes between HWC and CHW, then continue
to [Convolutions from Scratch](02-convolutions-from-scratch/).

Browse the [full Phase 4 lesson list](../../README.md#phase-4) or the
[cross-phase roadmap](../../ROADMAP.md).
