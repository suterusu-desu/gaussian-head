# Third-Party Notices

`gaussian-head` is original MIT-licensed source code. No proprietary model weights, actor captures, or non-commercial assets are vendored in this repository.

## Clean-Room MIT Ports Included

- **[Humanoit](https://github.com/humanoit/humanoit)** — MIT License (Copyright Avetis Zakharyan and Humanoit contributors). Clean-room Python ports of spectral skin chromophore/dermis response, procedural microrelief, ocular optics, and facial mechanics live under `gaussian_head/mesh/_support/` (`dermis.py`, `micro.py`, `optics.py`, `mechanics.py`).

## External Runtime Dependencies

External runtime dependencies are installed separately by the user under their respective licenses:

- **[gaussian-capture](../gaussian-capture)** — MIT License (subject-agnostic calibrated multiview registration, visual hull carving, EViL 3DGS, relighting core, and `splat-bundle` interchange).
- **[gaussian-hair](../gaussian-hair)** — MIT License (optional under `.[hair]` for strand binding, clearance, and Blender curve helpers).
- **[PyTorch](https://pytorch.org/)** — BSD-3-Clause License (core tensor, autograd, and CUDA compute runtime).
- **[NumPy](https://numpy.org/) & [SciPy](https://scipy.org/)** — BSD-3-Clause License.
- **[Pillow](https://python-pillow.org/)** — MIT-CMU License.
- **[google/GNM](https://github.com/google/GNM)** — Apache License 2.0 (optional `gnm-v4` fitting backend; canonical GNM v4 topology vertex index constants `SCLERA_SIDE_INDICES`, `CORNEAL_APEX_INDEX`, `LIMBUS_POINT_INDEX`, and the `5×19` interior `sticky_lips` contact grids follow the upstream Apache-2.0 GNM v4 mesh topology; GNM model archives such as `gnm_head.npz` are downloaded locally by the user).
- **[nerfstudio-project/gsplat](https://github.com/nerfstudio-project/gsplat)** — Apache License 2.0 (optional CUDA 3D Gaussian rasterizer under `.[cuda]`).
- **[embreex](https://github.com/trimesh/embreex) & [Intel Embree](https://github.com/RenderKit/embree)** — MIT / Apache License 2.0 (optional CPU raycasting under `.[mesh]`).
- **[OpenCV](https://opencv.org/)**, **[PyAV](https://github.com/PyAV-Org/PyAV)**, and **[OpenEXR](https://github.com/AcademySoftwareFoundation/openexr)** — Apache-2.0 / BSD-3-Clause (optional under `.[mesh]` and `.[raw]`).
- **[timm](https://github.com/huggingface/pytorch-image-models)** — Apache License 2.0 (optional, under `.[features]`; brings `torchvision`, `huggingface_hub`, `safetensors`, and `PyYAML`).
- **[DINOv2 ViT-S/14 weights](https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m)** — Apache License 2.0 (optional frozen features for `--dense --features`; downloaded on the user's machine).
- **[JAX](https://github.com/jax-ml/jax) & [Optax](https://github.com/google-deepmind/optax)** — Apache License 2.0 (optional dependencies for the official `google/GNM` v4 fitter under `.[gnm-fit]`).
- **[PySide6 / Qt for Python](https://www.qt.io/qt-for-python)** — LGPLv3 (optional desktop studio viewer extra under `.[ui]`, dynamically imported only when launching the interactive GUI).
- **[NVIDIA DiffusionRenderer](https://github.com/nv-tlabs/DiffusionRenderer)** — optional external remote delighting worker (`gaussian_head/mesh/delight_worker.py`); neither its source nor weights are bundled here, and users must comply with NVIDIA's model/code license terms if opting into remote delighting.
