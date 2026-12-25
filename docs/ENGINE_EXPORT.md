# Export a head to an engine or a ray tracer

```sh
python -m gaussian_head.raw.field export actor.json field.npz stage1.pt --out head.glb --ply
```

This reads a volumetric stage 1 parent on the CPU and writes one binary glTF file with
two primitives. The splats use the Khronos extension
[KHR_gaussian_splatting](https://github.com/KhronosGroup/glTF/tree/main/extensions/2.0/Khronos/KHR_gaussian_splatting),
so any viewer of that extension shows the neutral head. The carrier mesh follows as
triangles. `--ply` adds the neutral splats in the layout of the first 3DGS paper, which
3DGRUT imports and transcodes to ParticleField USD.

`--material material.npz` adds the channels of a [relightable head](relighting.md). The
material must be fitted to the same checkpoint. `--degree` limits the harmonics of the
baked color. An engine that lights the head itself does not need them. A head of 501,299
splats with its material takes 185 MiB at degree 3 and 99 MiB at degree 0.

## Channels

Units are metres, +Y up, +Z out of the face and +X to the actor's left. Quaternions are
xyzw. Attributes with a leading underscore are ours.

| Attribute | Content |
|---|---|
| `POSITION`, `KHR_gaussian_splatting:ROTATION`, `:SCALE`, `:OPACITY` | Neutral ellipsoid. The covariance is R diag(s²) Rᵀ, cut off at 3σ |
| `NORMAL`, `TANGENT` | Frame of the splat: thinnest axis turned out of the head, and longest axis. With a material, the frame of the carrier described below |
| `KHR_gaussian_splatting:SH_DEGREE_*` | Color under the lights of the capture, display sRGB |
| `_SPLAT_ID` | Number of the splat in its checkpoint, low 16 bits first |
| `_TRIANGLE`, `_LOCAL_POSITION`, `_LOCAL_ROTATION` | Triangle of the carrier, and the place in its frame in units of its size |
| `_RIGID` | Weights of the head and neck bone for loose hair, which ignores its triangle. 0, 0 otherwise |
| `_PART` | Index into `parts` of the contract |

A head with a material carries these too, all in linear light:

| Attribute | Content |
|---|---|
| `_ALBEDO`, `_SCATTER` | Color of the body, and the share of light that leaves elsewhere, per color |
| `_ROUGHNESS`, `_SPECULAR` | GGX roughness (alpha is its square) and reflectance at normal incidence |
| `_COAT`, `_COAT_ROUGHNESS` | Share covered by a film of water or sebum with F0 0.04, and its roughness |
| `_NORMAL_OFFSET` | (u, v) of the shading normal N + uT + vB, normalized |
| `_TISSUE` | Index into `tissues` of the contract. `hair` is shaded as a fiber along the longest axis |
| `_FRAME_CORNERS`, `_FRAME_WEIGHTS` | Three vertices of the carrier and their weights |

T, B and N are not the axes of the splat, which flip from one splat to the next. They
come from the posed carrier: N blends the area weighted normals of the three vertices, T
is the edge from the first to the second made perpendicular to N, and B is N × T.
`splat_export.mesh_frames` is the reference, and `NORMAL` and `TANGENT` hold the neutral
result. Splats with the tissue `cornea` have opacity 0, because they were trained to show
the studio's own highlights. The coat of the eye reflects the lights of the scene. Light
the head with these channels or show the baked color, but do not add the two.

The contract sits in `asset.extras` of the file. It names the parts, the bones and the
constants of the skinning.

## Pose the splats

`gaussian_head.volumetric.splat_export.pose` is the reference. An engine poses the
carrier mesh with GNM, then moves each splat with the affine map of its triangle,
averaged over the neighbors in `skinning.neighbours`. On a trained head with 483,920
splats outside the eyes, every center came within 0.002 mm of the trainer in strong
expressions with the head turned. A synthetic test holds the two together.

The engine still has to provide what depends on the camera or on the scene:

- the highlight and refraction of the cornea, whose splats are almost clear in the file
- the shade of the lids on the eyes
- the expression corrections of the second training stage, which are not exported

## Trace the splats

Build one bounding shape per splat from `POSITION`, rotation and scale at the 3σ cutoff,
as 3DGRT does, and refit it after `pose`. `_SPLAT_ID` stays the same from frame to frame,
so it can key temporal reuse. `splat_export.check` lists every violation of the contract.
Run it, or port it, before a file reaches the GPU.
