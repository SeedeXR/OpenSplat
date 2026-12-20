# Repository Organization

Single source of truth for **where things live** in OpenSplat and **why**. Updated whenever the
layout changes. Last reorg: Phase 1 (2026-06-25).

## Goals

1. Group C++ source by **responsibility**, not alphabetically.
2. Keep the build resilient: bare `#include "x.hpp"` keeps working because every `src/`
   subfolder is on the compiler include path in `../CMakeLists.txt`.
3. Separate **product code** (`src/`, `rasterizer/`) from **system docs** (`docs/`) and
   **tests** (`test/`).

## Top-level layout

```mermaid
flowchart TD
    ROOT["OpenSplat/"]
    ROOT --> SRC["src/ — C++ source by responsibility"]
    ROOT --> RAST["rasterizer/ — GPU/CPU backends (unchanged)"]
    ROOT --> TST["test/ — unit / integration / regression"]
    ROOT --> DOCS["docs/ — system documentation (dev & user)"]
    ROOT --> SCR["scripts/ — build / fetch-data / chunks / benchmark / docker"]
    ROOT --> GEN["output/ · splat_output/ · data/ (git-ignored, generated)"]
    ROOT --> CM["CMakeLists.txt · VERSION · README.md · AGENTS.md · Dockerfile*"]
    SRC --> APP["app/"] & IO["io/"] & MODEL["model/"] & RENDER["render/"] & COMMON["common/"]
```

```
OpenSplat/
├── CMakeLists.txt          # Build. Lists src/ paths; adds src/* to include path.
├── VERSION                 # Read by CMake at configure time.
├── README.md               # Canonical user build & usage docs.
├── AGENTS.md               # Hard rules for AI agents (PR/issue restrictions).
├── Dockerfile*             # Build images (CUDA/ROCm variants). Kept in root: `docker build .`.
├── .github/workflows/      # CI (ubuntu/macos/windows/cuda/rocm/docker).
├── rasterizer/             # GPU/CPU rasterizer backends (UNCHANGED by reorg).
│   ├── gsplat/             #   CUDA / HIP kernels (.cu/.cuh) + bindings.
│   ├── gsplat-cpu/         #   CPU fallback implementation.
│   └── gsplat-metal/       #   Apple Metal implementation (.mm/.metal).
├── src/                    # OpenSplat C++ sources, grouped by responsibility.
│   ├── app/                #   Executables & UI.
│   ├── io/                 #   Dataset / SfM loaders & point-cloud IO.
│   ├── model/              #   Gaussian model & training components.
│   ├── render/             #   Projection & rasterization glue + losses.
│   └── common/             #   Shared helpers: cv_utils, tensor_math, utils, constants,
│                           #     resource.{hpp,cpp} (resource-aware process contract).
├── man/                    # opensplat.1.in — man page template (@OPENSPLAT_MAN_VERSION@).
├── test/                   # Test suite (unit/ integration/ regression/). Build: -DOPENSPLAT_BUILD_TESTS=ON.
├── scripts/                # build · fetch_test_data · make_chunks · smoke · benchmark · bench_resource · docker-build.
├── docs/                   # System documentation (dev & user) — this folder.
│
└── (generated, git-ignored)
    ├── output/             # Compiled binaries (when built via scripts/build.sh; raw cmake -> build/).
    ├── splat_output/       # Trained splats (.ply/.splat) — run with -o splat_output/<name>.ply.
    └── data/               # Downloaded datasets (scripts/fetch_test_data.sh) + data/chunks/.
```

> **Git-ignored** (not pushed): `output/`, `splat_output/`, `data/`, `build/`.
> The public repo carries code, system docs (`docs/`), tests (`test/`), and helper `scripts/`.

## `src/` module map

| Folder | Files | Responsibility |
| ------ | ----- | -------------- |
| `src/app` | `opensplat.*`, `simple_trainer.cpp`, `visualizer.*` | CLI entry points, training driver, optional viewer. |
| `src/io` | `input_data.*`, `colmap.*`, `nerfstudio.*`, `opensfm.*`, `openmvg.*`, `point_io.*`, `zip_utils.*`, `undistort.*`, `image_store.*`, `image_pipeline.*` | Read datasets (COLMAP/Nerfstudio/OpenSfM/OpenMVG, or a `.zip`) + point clouds → `InputData`; preprocess images into a compressed cache and decode them on demand. |
| `src/model` | `model.*`, `spherical_harmonics.*`, `rad.*`, `kdtree_tensor.*` | Gaussian model (densify/prune, LR schedule), SH color, `.rad` export, KD-tree. |
| `src/render` | `project_gaussians.*`, `rasterize_gaussians.*`, `ssim.*`, `gsplat.hpp`, `tile_bounds.hpp` | Project/rasterize Gaussians, SSIM loss; `gsplat.hpp` selects the backend. |
| `src/common` | `cv_utils.*`, `utils.hpp`, `tensor_math.*`, `constants.hpp`, `sysinfo.*`, `resource.*` | OpenCV helpers, utilities, tensor math, constants, RAM/PID queries (`sysinfo`), and the resource-aware **process contract** (`resource.hpp/.cpp` — host detection + RAM/VRAM/Gaussian-budget policy; cross-platform Linux+macOS). |

## How the build resolves includes after the move

All local includes are **bare quoted** (`#include "model.hpp"`). They keep resolving because
`../CMakeLists.txt` defines `OPENSPLAT_INCLUDE_DIRS` (all five `src/` subfolders) and adds it to
both the `opensplat` and `simple_trainer` targets, alongside `${PROJECT_SOURCE_DIR}/rasterizer`.
**No `#include` statements needed rewriting.** `rasterizer/` was not moved, so its angled
includes (`<gsplat/config.h>`) are unaffected.

## Deliberately NOT moved

- `rasterizer/` — self-contained backend kernels with their own include + CI language detection.
- **Dockerfiles** — kept in root so `docker build .` works and matches `.github/workflows/docker.yml`
  (`file: ./Dockerfile`). Variant selection is wrapped by [`../scripts/docker-build.sh`](https://github.com/SeedeXR/OpenSplat/blob/main/scripts/docker-build.sh).
- `VERSION`, `README.md`, `.github/` — referenced by path or tooling.

## Invariants (do not break)

1. Every `src/` subfolder holding a header **must** be listed in `OPENSPLAT_INCLUDE_DIRS`.
2. Adding a `.cpp` → add it to `OPENSPLAT_SRC_FILES` (or the relevant target).
3. Keep `gsplat.hpp` in `src/render/` — it is the single switch between `rasterizer/` backends.
4. Re-run the verification below after any move.

## Verification

```bash
# 1. Every src/*.cpp referenced in CMakeLists exists:
for p in $(grep -oE 'src/[a-z]+/[a-z_]+\.cpp' CMakeLists.txt | sort -u); do
  test -f "$p" && echo "OK  $p" || echo "MISSING $p"
done
# 2. Every bare-included header resolves on the include path
#    (src/app src/io src/model src/render src/common rasterizer rasterizer/gsplat*).
```

A full compile additionally needs LibTorch + OpenCV; **CI is the authoritative build check**
(this 16 GB Apple Silicon machine may not build every backend). See
[`testing.md`](testing.md).
