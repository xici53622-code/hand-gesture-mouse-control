# Hand Gesture Recognition & Mouse Control

A two-stage computer-vision pipeline that turns hand gestures into mouse actions:

**RGB frame → LiteHRNet (21 hand keypoints) → keypoint features → gesture classifier (4 classes) → PyQt5 desktop app / mouse control**

This repository is the cleaned-up archive of my undergraduate neural-network practice project (NUIST, 2025). It contains the keypoint detector, dataset preparation scripts, training code, the PyQt5 GUI and a demo screenshot.

![demo](docs/demo.jpg)

> The screenshot shows the PyQt5 app: image/video/camera input on the left, hand keypoints and bounding boxes on the right.

---

## 1. Pipeline

```
              ┌────────────────────┐      heatmaps (21 × H × W)      ┌─────────────────────┐
  camera / ──▶│  LiteHRNet         │ ───────────────────────────────▶│  keypoint decoder   │
  image /     │  (keypoint model)  │                                 │  argmax → 21 × (x,y)│
  video       └────────────────────┘                                 └──────────┬──────────┘
                                                                                │ 42-d feature
                                                                                ▼
              ┌────────────────────┐    gesture id (0-3)        ┌─────────────────────────┐
  PyQt5 GUI ◀─│  gesture head      │ ◀──────────────────────────│  ResNet / MLP classifier│
  mouse ctrl  │  mapping           │                            │  (drag/move/L/R click)  │
              └────────────────────┘                            └─────────────────────────┘
```

- **Keypoint stage**: `LiteHRNet` (lightweight HRNet, 3 branches, spatial weighting / SE-style channel attention) predicts a heatmap per keypoint on the 256×256 input. Best checkpoint: `weights/litehrnet_best_model.pth`.
- **Gesture classes** (4): `0 Drag_and_drop`, `1 move`, `2 right_click`, `3 left_click`.
- **Interaction**: the keypoint coordinates are mapped to mouse actions (move cursor, left click, right click, drag) via `pyautogui`; the GUI wraps the same logic for images, video files and live camera.

---

## 2. Repository layout

```
.
├── src/
│   ├── hand_tracking.py                # MediaPipe Hands wrapper (21 landmarks, bbox, finger tips)
│   ├── litehrnet.py                    # LiteHRNet definition (21 keypoints, heatmap head)
│   ├── processing.py                   # COCO-FreiHAND PyTorch Dataset
│   ├── prepare_freihand_coco.py        # Convert FreiHAND annotations to COCO format
│   ├── train_litehrnet_keypoints.py    # Train keypoint detector (Gaussian heatmap MSE)
│   ├── build_gesture_dataset.py        # Build 4-class gesture dataset from JSON annotations + augmentation
│   ├── train_gesture_classifier.py     # Train classifier on keypoint features (reference implementation)
│   ├── realtime_mouse_control.py       # Camera → keypoints → mouse control loop
│   ├── gui_app.py                      # PyQt5 desktop app
│   └── legacy/                         # Early MediaPipe-only prototypes (mouse/volume/demo)
├── weights/litehrnet_best_model.pth    # Trained LiteHRNet checkpoint (155 KB)
├── docs/demo.jpg                       # App screenshot
├── requirements.txt
└── LICENSE
```

### File mapping from the course version

| Course file | This repo |
|---|---|
| `HandTrackingModle.py` | `src/hand_tracking.py` |
| `LiteHRnet.py` | `src/litehrnet.py` |
| `实现.py` | `src/train_litehrnet_keypoints.py` |
| `实现2.py` | `src/train_gesture_classifier.py` |
| `分类数据集构建.py` | `src/build_gesture_dataset.py` |
| `数据预处理.py` | `src/prepare_freihand_coco.py` |
| `交互模块.py` | `src/realtime_mouse_control.py` |
| `GUI.py` | `src/gui_app.py` |
| `AI mouse control.py`, `GUI2.py`, `VolumeHandControl.py`, `1.py`, `MyNewgameHandTracking.py` | `src/legacy/` |

Hard-coded `D:\...` paths were replaced with relative paths (`data/hand_classify`, `data/FreiHAND`, `weights/...`) so the repo is portable.

---

## 3. Data layout expected by the scripts

```
data/
├── hand_classify/                 # gesture classification set (4 classes)
│   ├── Drag_and_drop/  *.jpg + Drag_and_drop.json
│   ├── move/           *.jpg + move.json
│   ├── right_click/    *.jpg + right_click.json
│   └── left_click/     *.jpg + left_click.json
└── FreiHAND/                      # keypoint dataset (public)
    ├── training/rgb/*.jpg
    ├── annotations/freihand_train.json
    └── freihand_coco_train.json   # produced by prepare_freihand_coco.py
```

- **FreiHAND** is a public 21-keypoint hand dataset; download it from the official page and run `python src/prepare_freihand_coco.py` to generate the COCO-style annotation.
- The 4-class gesture set was collected and annotated by the project team; it is not included here because of size. Each JSON stores polygon/keypoint annotations used by `build_gesture_dataset.py`.

---

## 4. Quick start

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

```bash
# 1) keypoint detector (optional if using the provided checkpoint)
python src/train_litehrnet_keypoints.py

# 2) 4-class gesture classifier
python src/train_gesture_classifier.py

# 3) desktop app (run from repo root so relative weight paths resolve)
python src/gui_app.py
```

`src/legacy/ai_mouse_control_mediapipe.py` is a standalone MediaPipe-only mouse demo that does not need the LiteHRNet head.

---

## 5. Implementation details

- **Heatmap loss**: MSE between predicted 21-channel heatmaps and Gaussian targets (σ = 2, 64×64); Adam, lr = 1e-3, batch size 16.
- **LiteHRNet**: 3 branches, `SpatialWeighting` channel attention, upsampling + 1×1 fusion; input 256×256.
- **Gesture dataset**: random rotation (±20°), random resized crop (256, scale 0.8–1.0), horizontal flip; 80/20 train/test split; light "augment-before-use" option in `build_gesture_dataset.py`.
- **GUI**: Qt5 + OpenCV; buttons for image file / camera toggle; overlays keypoints and gesture label.

---

## 6. Known limitations / Roadmap

I kept the code close to the course submission; a few pieces were unfinished and are marked here for transparency:

1. **Classifier weights**: the 4-class classifier weights (`resnet_best_model.pth`) were not saved, and `src/resnet50.py` from the course version is missing. `train_gesture_classifier.py` therefore falls back to `torchvision`'s ResNet definition and only trains for 1 epoch as a demo.
2. **GUI classifier head**: `gui_app.py` currently builds a torchvision ResNet-50 and feeds it a flattened 42-d keypoint vector — a placeholder that needs to be replaced by the trained keypoint classifier before live inference. Keypoint detection and all UI flows work.
3. **Accuracy**: the only number recorded in the team slides was a Random-Forest baseline (≈ 44% accuracy); I have not reported a final deep-model accuracy because the final evaluation was not archived.

**Next steps I plan** (tracked as issues): add a small MLP/1D-CNN classifier trained on keypoint features, export weights, wire it into `gui_app.py`, and record accuracy / confusion matrix on a held-out set.

---

## 7. License

MIT License. See [LICENSE](LICENSE). Third-party components keep their own licenses (MediaPipe, LiteHRNet, FreiHAND).
