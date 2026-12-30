# GNM TouchDesigner Studio — Google GNM v4 Head + Body + NLF 3D SMPL (Native GPU POPs)

![GNM v4 OpenXR running natively on GPU POPs in TouchDesigner 2025: Cerulean + 729 Landmarks, Polygonal Shatter Hologram, and Neural Plexus Web](docs/td_preview.png)

Real-time **Google GNM v4 Head (OpenXR 729-LM)** and **Google GNM v4 Body (37,105 verts / 88-Joint Swing-Twist Rig)** running **100% natively inside TouchDesigner 2025+** using **GPU POPs (Point Operators)**, **NLF-L / NLF-S 3D SMPL (PyTorch CUDA)** as the default full-body engine, and **ONNX Runtime DirectML** (for GLR 729 Head + universal non-CUDA Body fallback) — no external servers, no OSC/Spout bridges, no SnapML or NVIDIA AR SDK required.

> **Tutorials on tolchx.com:**
> - **Part 1 — GNM Head + 729-LM + RTX Hair + Particles + Mesh FX:** [tolchx.com/blog/gnm-lens-studio-touchdesigner-pops](https://tolchx.com/blog/gnm-lens-studio-touchdesigner-pops)
> - **Part 2 (v2.1) — GNM Body v4 + NLF 3D SMPL (CUDA) + AR Video Overlay 1:1 + Antigravity/MCP Setup:** [tolchx.com/blog/gnm-body-v4-touchdesigner-pops-v2](https://tolchx.com/blog/gnm-body-v4-touchdesigner-pops-v2)

Adapted from [boona13/GNM-Lens-Studio](https://github.com/boona13/GNM-Lens-Studio) and extended with Google's official [GNM Body v4](https://google.github.io/GNM/body/index.html) (`gnm_body.npz`, Apache 2.0) and [NLF — Neural Localizer Fields](https://github.com/isarandi/nlf) (NeurIPS 2024) to take full advantage of TouchDesigner 2025's GPU POP compute architecture. The original Lens Studio project (`GNM Adaptive.esproj`, `Assets/`, `Conversion/`) remains intact in this repository.

---

## What's New in v2.1 — Native NLF-L / NLF-S 3D SMPL (CUDA) + 1:1 AR Video Overlay (`GNM_Body_Studio`)

![Live TouchDesigner 2025.32460 AR Video Overlay 1:1 running at 60 FPS with 0.1 ms NLF 3D Cache across Crouch, Dive Launch, and Inverted Plow poses on original acrobatics footage by @bgirldrastic](docs/td_nlf_ar_overlay_triptych.jpg)

![Live TouchDesigner 2025.32460 NLF-L 3D SMPL Async (60 FPS, score 0.95, FK 0.61 ms) on synthetic waving studio avatar](docs/td_nlf_live_wave.jpg)

### Default 3D SMPL Full-Body Engine (`NLF-L` / `NLF-S` CUDA) + Graceful DirectML Fallback
- **NLF-L & NLF-S 3D SMPL (PyTorch CUDA) by Default:** Runs `nlf_l_multi_0.3.2.torchscript` (highest accuracy for extreme acrobatics, floor work, inversions, and 360° turns) or `nlf_s_multi_0.2.2.torchscript` (faster live webcam tracking) natively inside TouchDesigner 2025's Python 3.11 process with automatic ABI-safe `site-packages` & CUDA DLL resolution. Automatically falls back to **MediaPipe BlazePose Full ONNX (DirectML)** on AMD/Intel or non-CUDA systems.
- **Exact Conjugate SMPL-24 → GNM-64 Retargeting (Pure SO(3)):** Maps SMPL T-pose world rotations into Google GNM Body v4's A-pose 64-joint hierarchy via `R_gnm_world[j] = C @ R_smpl_world[s] @ Q_j` (`C = diag(1, -1, -1)`), eliminating Euler gimbal lock and achieving **`15.1 px` mean / `19.9 px` P95 error with `0` flips across 1,010 extreme acrobatic frames** (original acrobatics reference video by [**@bgirldrastic**](https://www.youtube.com/shorts/z0tshv1pXMw)).
- **3 Seamless Workflow Modes (`Syncmode` + `Viewmode`):**
  1. **Realtime Async (`60 FPS` TD):** Non-blocking background CUDA thread with SLERP quaternion interpolation (`NLF-L` ~82.7 ms / `NLF-S` ~51.7–58.2 ms AI while TouchDesigner renders smoothly at **60.0 FPS**).
  2. **Frame-Locked + `Bake Video Cache` (`0.1 ms` / 0-Lag):** One-click batch-8 GPU pre-baking writes `<video>.nlf_cache.npz` into `gnm_body_weights/video_caches/` so any `.mp4` plays and scrubs at **60.0 FPS with zero lag**.
  3. **1:1 Perspective AR Video Overlay (`Viewmode = overlay`):** Positions `cam_body` at `(0, 0, 0)` with `viewanglemethod = 'vertfov', fov = 52.0°`, applies exact metric `(tx, ty, -tz)` root translation, hides the studio grid, switches to Studio Clay shading, and renders opaque obsidian pillarboxes for vertical 9:16 footage.

![12 hardest extreme acrobatic poses audited across 1,010 frames (original footage by @bgirldrastic): NLF-L 3D SMPL -> GNM Body v4 with 15.1 px mean error and 0 flips](docs/td_nlf_acrobatics_12poses.jpg)

#### Live Measured Benchmarks inside TouchDesigner 2025.32460 (NVIDIA RTX 4090)

| Mode / Tracker | Input / Batch | Tracking Latency | 88-Joint FK + POP LBS | TouchDesigner FPS | Best For |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **NLF 3D Cache (0-Lag)** | 1080×1920 (`.nlf_cache.npz`) | **`0.1 ms`** | `0.57–0.98 ms` | **`60.0 FPS`** | Video files, 1:1 AR Overlay, frame scrubbing |
| **NLF-S Fast Async (CUDA)** | 960px max · B=1 · FP32 | **`51.7–58.2 ms`** (~18.5 FPS AI) | `0.60 ms` | **`60.0 FPS`** | Live webcam & reactive stage tracking |
| **NLF-L Async (CUDA)** | 960px max · B=1 · FP32 | **`82.5–83.4 ms`** (~12.1 FPS AI) | `0.61 ms` | **`60.0 FPS`** | Highest-accuracy live 3D tracking |
| **NLF-L Offline Bake** | 1080×1920 · B=12 · aug=2 | **`38.9 ms/fr`** (`25.7 FPS`) | — | Batch GPU | Pre-baking 1,010 frames in `39.4 s` |
| **BlazePose Full (DirectML)** | 1280×720 · ONNX DX12 | **`3.9–10.0 ms`** | `0.69 ms` | **`60.0 FPS`** | Universal fallback (AMD / Intel / no CUDA) |

---

## Core GNM Body v4 Highlights (`/project1/GNM_Body_Studio`)

![Synchronized TouchDesigner GNM Body v4 verification on 3/4 T-Pose, Running Stride, and Deep 3/4 Squat at 3.9–4.8 ms DirectML tracking](docs/td_body_poses_verification.jpg)

- **Dedicated Modular Container (`/project1/GNM_Body_Studio`):** Fully separated from `/project1/GNM_POP_Studio` (Head) with color-coded **`annotateCOMP`** network boxes across `/project1`, `GNM_POP_Studio`, and `GNM_Body_Studio`.
- **100% GPU 5-Weight Linear Blend Skinning (`glslPOP`):** Evaluates all **`37,105` vertices / `74,000` triangles** in a single `glslPOP` compute shader (`glsl_body_lbs` + `normalPOP`) using lossless `rgba32float` `scriptTOP` skinning tables (`max_nnz = 5`, `sum_err = 0.000000`) driven by an `88 × 3 RGBA32F` affine skinning matrix texture.
- **Exact Google 88-Joint Swing-Twist Rig (`0.52 ms` FK):** Implements `gnm_xnp.py` & `gnm_deformation_rig.py` (`64` bone-aligned control joints + `24` procedural limb twist helpers preventing LBS candy-wrapper collapse), full `352`-dim decoupled identity (`61` skeletal scale modes via `skeletal_pca_mapping` + `100` body + `100` face + `80` teeth + `8` hand + `3` eyes), and `383`-dim GNM Head-compatible expressions with optional live head coupling from `GNM_POP_Studio/GLR_Tracker`.
- **Upgraded Biomechanical Fallback (BlazePose Full DirectML · `2.61 ms` CPU):** Temporal landmark-derived ROI + scene-cut auto-reset, `-5.5°` monocular pitch calibration + 2D-XY fusion, true 1-DoF anatomical knees (`0°..148°`) & pole-plane aligned elbows using Google's exact `bone_orientations[:, :, 1]`, and a vectorized **Per-Joint Quaternion One-Euro Filter (`NLERP`)**.
- **Fulldome & 360° Projection Ready (`Rendermode`):** Both `GNM_POP_Studio` and `GNM_Body_Studio` support `render2d`, `fisheye180`, `dualparaboloid`, and `cubemap` with automatic `lineMAT` → `phongMAT` dome fallbacks (**0 errors / 0 warnings** across all modes).

### Synthetic Body Demos & Closed-Loop Benchmarks (Zero Webcam Required)

All body test images, reels, and motion benchmarks live in **`TouchDesigner/test_media/`** using **100% synthetic studio avatars** (zero personal photos):

| Asset (`TouchDesigner/test_media/`) | Contents | Use |
| :--- | :--- | :--- |
| `body_01_apose.jpg` .. `body_07_squat_side.jpg` | 7 synthetic studio shots: Frontal A-Pose, Asymmetric Wave, 3/4 T-Pose, Frontal Star V, Dance Reach, 3/4 Running Stride, Deep 3/4 Side Squat | Default live verification (`body_02_wave.jpg`) |
| `body_synthetic_shots_demo.mp4` (`14.0 s`, 420f, 30 fps) | Animated H.264 showcase reel cycling all 7 synthetic studio shots with subtle camera motion & crossfades | Synthetic showcase reel |
| `motion_01_simple.mp4` + `_gt.npz` (`6.0 s`, 180f) | Continuous synthetic simple motions (Arm Raises, Alternating Waves, Deep 3/4 Squats, Torso Yaw Twists) with exact 64-joint GT | Closed-loop accuracy benchmark (`11.73°` 3D / `4.07°` 2D / 100% det) |
| `motion_02_complex.mp4` + `_gt.npz` (`8.0 s`, 240f) | Continuous synthetic complex motions (`±65°` Walk Yaw Sweep, High-Knee Sprint, Front Kick + Guard, Dance Reach + Lunge) with exact 64-joint GT | Occlusion & fast-motion stress test (`15.07°` 3D / 100% det) |

![Side-by-side synthetic body shots 1–4: Frontal A-Pose, 3/4 T-Pose, Star V, and Dance Reach](docs/td_body_shots_1_4.jpg)

![Closed-loop benchmark on motion_01_simple.mp4: Ground-Truth synthetic video vs upgraded BlazePose DirectML + 2-Bone Pole-Plane IK + Quaternion One-Euro](docs/td_body_motion_simple.jpg)

![Closed-loop benchmark on motion_02_complex.mp4: Walk Yaw Sweep, High-Knee Sprint, Front Kick, and Dance Reach + Lunge](docs/td_body_motion_complex.jpg)

---

## GNM Head Highlights (`/project1/GNM_POP_Studio`)

- **100% In-Process 60 FPS GPU Pipeline:** Runs `Assets/GLR.onnx` (**Google GLR Head Small v4**, 729 facial landmarks) via `onnxruntime-directml` with **frame-locked `0-lag` sync mode** (`~2.8 ms` DirectML inference + `~3.4–6.2 ms` solver) or **async 60 FPS worker mode** with a vectorized One-Euro Filter.
- **Zero-SDK Face Acquisition:** Uses OpenCV's lightweight **YuNet ONNX** (`230 KB`) on frame 1, then hands off to a smooth self-tracking crop driven directly by the 729 GLR landmarks.
- **Joint 6-DoF + 24 Identity + All 68 OpenXR Expressions Solver:** Single float32 BLAS Gauss-Newton solver simultaneously optimizes **24 GNM PCA identity modes**, **all 68 OpenXR expressions** (including binocular dark-iris gaze tracking `< 0.2 ms` and **signed-axis 5-DoF tongue tracking** with double-gated rest suppression, lip anti-clipping, and a live `Enabletongue` toggle), and exact **6-DoF camera pose** (**`0.90–1.26 px`** median alignment error).
- **GPU POP Morph Bank (`glslPOP`) + 14,400-Strand RTX Raytraced Hair (`GNM_Hair_POP`) + Particles & 5 Mesh FX:** All 93 float32 morph targets evaluated in GPU POPs, 14,400 hair strands (`172,800` vertices) with hardware `rayQueryEXT` real-mesh collision (`~0.87 ms` GPU), live face-emitted POP particles, and 5 sculptural Mesh FX.

![Synthetic RGB inputs, live TouchDesigner 0-lag overlay with 729 landmarks, and 100% 3D GNM Cerulean renders across 5 expressions](docs/td_synthetic_validation.jpg)

![Live TouchDesigner binocular iris and pupil gaze tracking across Center, Left, Right, Up, and Side Glance](docs/td_eye_gaze_tracking.jpg)

---

## Quick Start (TouchDesigner 2025+ on Windows)

### Requirements
- **Windows 10 / 11** with an **NVIDIA CUDA GPU** for default NLF-L / NLF-S 3D SMPL tracking (tested on **RTX 4090**; AMD/Intel DX12 GPUs automatically fall back to BlazePose Full DirectML)
- **TouchDesigner 2025.30000+** (tested on **2025.32460**, POP family required)
- Python 3.11+ with `pip` (PyTorch CUDA for Python 3.11 if using NLF-L/S) and `git`

### Option A (Easiest): AI-Assisted Setup with Google Antigravity / Claude / Cursor + TDMCP
Paste this prompt into **Google Antigravity** (or any MCP-enabled coding agent connected to [tolchx/TDMCP](https://github.com/tolchx/TDMCP)):

```text
Clone https://github.com/tolchx/gnm-touchdesigner-studio, run TouchDesigner/setup_td.ps1
to install isolated Python 3.11 dependencies and download GNM Body v4 + NLF-L/NLF-S weights,
then open TouchDesigner/GNM_POP_Studio_v1.9.toe and verify via TDMCP that
/project1/GNM_Body_Studio runs at 60 FPS with NLF-L 3D SMPL (CUDA) and 0 errors.
```

### Option B.1: Manual 2-Step Setup in PowerShell
```powershell
# 1. Clone the repository
git clone https://github.com/tolchx/gnm-touchdesigner-studio.git
cd gnm-touchdesigner-studio

# 2. Run the unified setup script (Head + Hair RTX + Body v4 + NLF-L/S + BlazePose fallback)
powershell -ExecutionPolicy Bypass -File .\TouchDesigner\setup_td.ps1
```

### Option B.2: Manual macOS with Apple Silicon

```bash
# 1. Clone the repository
git clone https://github.com/tolchx/gnm-touchdesigner-studio.git
cd gnm-touchdesigner-studio

# Virtual environment venvTD311, with Python 3.11, numpy y opencv-python

./TouchDesigner/setup_td_macos.sh
```

The script checks ONNX Runtime/CoreML, downloads YuNet, GNM Body v4, and BlazePose, and generates the head, hair, and body assets required by the project. NLF-L/S requires CUDA and is not available on Apple Silicon.

> Body tracking must use **BlazePose**.

### 3. Open the Ready-to-Run `.toe`
- **Fastest (recommended):** Open **`TouchDesigner/GNM_POP_Studio_v1.9.toe`** directly in **TouchDesigner 2025+**. Both `/project1/GNM_POP_Studio` (Head) and `/project1/GNM_Body_Studio` (Body with **NLF-L 3D SMPL** default) start running immediately on synthetic demo media with **TDMCP `v1.2.0`** pre-installed and all paths portable via `project.folder`.
- **To run 1:1 AR Video Overlay on any `.mp4` at 60 FPS (0-Lag):**
  1. Select `/project1/GNM_Body_Studio` → **`Body Controls`**
  2. Set `Mediafile` to your `.mp4` path and pulse **`Bake Video Cache`** once
  3. Set `Syncmode = Frame-Locked (0-Lag Video / Cache)` and `Viewmode = AR Video Overlay`
- **Or rebuild modules programmatically from Textport (`Alt + T`):**
```python
exec(open(r"<path-to-repo>\TouchDesigner\build_td_network.py", encoding="utf-8").read())
exec(open(r"<path-to-repo>\TouchDesigner\build_hair_pop.py", encoding="utf-8").read())

import sys; sys.path.insert(0, r"<path-to-repo>\TouchDesigner")
import build_body_pop; build_body_pop.build_gnm_body_studio()
```

---

## Modular Architecture (`/project1` — Separated via `annotateCOMP`)

```text
/project1
 ├── [AMBER]  TDMCP v1.2.0 (:13316/mcp) ──► Live AI control (Antigravity / Claude / Cursor / Hermes)
 │
 ├── [BLUE]   GNM_POP_Studio (Head · 17k verts / 93 morphs / 729-LM / 14.4k Hair / Particles / 5 FX)
 │     ├── VideoIn ──► GLR_Tracker (YuNet + GLR.onnx DirectML + Joint GN Solver + Iris + 5-Axis Tongue)
 │     ├── GNM_Assets (rgba32float scriptTOP banks)
 │     ├── GNM_POP_Deformer (glslPOP 93 morphs + neck skinning + normalPOP)
 │     ├── GNM_Landmarks_POP / GNM_Particles_POP / GNM_Mesh_FX_POP / GNM_Hair_POP (RTX rayQueryEXT)
 │     └── Render_Stage (2D + Fisheye 180 / Dual Paraboloid / Cubemap) ──► /project1/null_gnm_preview
 │
 └── [TEAL]   GNM_Body_Studio (Full Body · 37.1k verts / 88-Joint Swing-Twist / NLF-L & NLF-S CUDA)
       ├── Body_VideoIn (moviefileinTOP / videodeviceinTOP -> 1280x720 fitbest)
       ├── Body_Assets (lossless rgba32float scriptTOP: skin_j, skin_w, meta)
       ├── Body_Tracker (GNMBodyEngine + NLF-L/S CUDA Async/Cache + BlazePose DML Fallback)
       │     ├── out_bind (256x145 rgba32float dirty-cached identity+expression bind mesh)
       │     └── out_skinmats (88x3 rgba32float live swing-twist affine matrices)
       ├── Body_POP_Deformer (fileinPOP 37.1k -> attributePOP -> glslPOP 5-weight LBS -> normalPOP)
       ├── Body_Rig_POP (live 64-joint 3D skeleton overlay POP)
       └── Body_Render_Stage (Cerulean / Clay / Chrome / Wire / Points / 1:1 AR Overlay + Dome/360) ──► /project1/null_body_preview
```

---

## Custom Parameter Reference

### `/project1/GNM_Body_Studio` (5 Pages)
1. **`Body Controls`**: `Enablebody`, `Tracksource` (`NLF-L 3D SMPL (CUDA)` / `NLF-S 3D SMPL Fast (CUDA)` / `BlazePose Full DirectML` / `Manual / Pose Presets` / `External CHOP / OSC`), `Syncmode` (`Realtime Async (60 FPS TD)` / `Frame-Locked (0-Lag Video / Cache)`), `Bakevideo` (one-click `.nlf_cache.npz` pre-baker), `Videosource` (`Movie / Synthetic Image` / `Webcam Live`), `Camdevice`, `Mediafile` (defaults to `test_media/body_02_wave.jpg`), `Mirror`, `Smoothing`, `Trackstride`, `Groundplant` (`y = 0`), `Showrig`, `Showmesh`, `Viewmode` (`cerulean`, `clay`, `chrome`, `wireframe`, `points`, `overlay`), `Rendermode` (`render2d`, `fisheye180`, `dualparaboloid`, `cubemap`), `Overlayblend`, `Orbitcam`, `Camdist`, `Camheight`, `Resetpose`.
2. **`Skeleton Scale` (61 `skel_*` modes)**: `Heightscale`, `Torsoheight`, `Armlength`, `Leglength`, `Shoulderwidth`, `Headscale`, `Handscale`, `Footscale`, `Skelpca0..5` (`skeletal_pca_mapping` `61×61`), `Resetskeleton`.
3. **`Identity Shape` (291 soft-tissue/part modes)**: `Bodyid0..5`, `Faceid0..3`, `Handid0..1`, `Teethid0`, `Eyesid0`, `Randomizebody` (352D sampling), `Resetshape`.
4. **`Body Pose` (64 control joints)**: `Posepreset` (`apose`, `tpose`, `wave`, `contrapposto`, `squat`), root `Roottx/y/z`, XYZ rotations for `Hips`, `Spine`, `Neck`, `Head`, `L/R Arm`, `L/R Hand`, `L/R Leg`, flexion for `L/R Elbow`, `L/R Knee`, `L/R Foot`, and `L/R Hand Fist Curl`.
5. **`Expressions` (383-dim GNM Head compatible)**: `Coupleglrhead`, `Exprgain`, `Jawexpr`, `Smileexpr`, `Blinkexpr`, `Tongueexpr`, `Pupilsize`, `Resetexpr`.

### `/project1/GNM_POP_Studio` (6 Pages)
- **`GNM Controls`**, **`POP Visuals`**, **`POP Particles`**, **`POP Mesh FX`**, **`POP Hair`**, and **`Manual Test`** — full 729-LM DirectML facial tracking, binocular iris gaze, 5-axis tongue toggle (`Enabletongue`), 14,400-strand RTX hair, particles, 5 Mesh FX, and Fulldome/360° projection.

---

## Implementation Notes & Privacy

- **NLF TorchScript Precision & TD ABI Safety:** NLF TorchScript models run strictly in FP32 (`autocast(float16)` triggers `Half vs Float` inside `ptu3d.lookat_matrix`). `NLFSMPLTracker.__init__` automatically prioritizes Python 3.11 ABI-matched `site-packages` and `torch/lib` DLL paths inside TouchDesigner 2025 GUI so a user-configured Python 3.13 module path cannot corrupt `c10.dll`.
- **1:1 Perspective Camera Lock:** `Body_Render_Stage/cam_body` uses `viewanglemethod = 'vertfov'` and `fov = 52.0°` at `(0, 0, 0)` in `overlay` mode so both 16:9 and `fitbest`-letterboxed 9:16 videos align 1:1 without FOV distortion.
- **Fulldome / 360° Compatibility:** Both `Render_Stage` and `Body_Render_Stage` automatically swap `lineMAT` references to `phongMAT` dome equivalents in `fisheye180` / `dualparaboloid` / `cubemap` modes with zero warnings.
- **Privacy:** All face and body inference runs 100% locally in memory. Zero personal webcam photos or personal local paths exist in this repository.

---

## Attribution

- TouchDesigner 2025+ native POPs architecture (Head + Body + NLF-L/S CUDA + AR Overlay + RTX Hair + Particles + Mesh FX + DirectML IK runtime) by **tolchx** ([tolchx.com](https://tolchx.com)).
- Original Lens Studio port (`GNM Adaptive`) by **Ibrahim Boona** ([boona13/GNM-Lens-Studio](https://github.com/boona13/GNM-Lens-Studio)).
- Extreme acrobatics test footage used for the 1,010-frame AR overlay benchmark by [**@bgirldrastic**](https://www.youtube.com/shorts/z0tshv1pXMw) (original YouTube Short).
- Built with [Google GNM & GNM Body v4](https://google.github.io/GNM/body/index.html) (`google/gnm-v4`, Apache 2.0), [NLF — Neural Localizer Fields](https://github.com/isarandi/nlf) (István Sárándi, NeurIPS 2024), [Google GLR v4](https://huggingface.co/google/glr-v4), [MediaPipe BlazePose ONNX](https://huggingface.co/unity/inference-engine-blaze-pose) (Apache 2.0), and [OpenCV Zoo YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet). See [LICENSE](LICENSE) and [NOTICE](NOTICE).
