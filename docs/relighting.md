# Relightable material

The bound head of `raw.field_train` stores colors with the studio light in them. This optional stage replaces them by a material and an explicit light. It changes no other stage, and it keeps geometry, opacity and binding frozen.

```text
python -m gaussian_head.volumetric.relight fit CAPTURE --config actor.json --field field.npz --checkpoint stage1.pt --material material.npz
python -m gaussian_head.volumetric.relight light --toward -1 -0.6 -0.9 --config actor.json --field field.npz --checkpoint stage1.pt --material material.npz --picture lit.png
```

A direction points from the head to the lamp in capture space: +X to the actor's left, +Y down, -Z out of the face.

## Channels

| Name | Shape | Meaning |
|---|---|---|
| `albedo` | N, 3 | Diffuse color, linear Rec. 709 |
| `roughness` | N | GGX alpha is its square |
| `specular` | N | Reflectance at normal incidence (F0) |
| `coat`, `coat_roughness` | N | Share and roughness of a wet film with F0 0.04 |
| `scatter` | N, 3 | Softens the terminator, and the share of light that passes thin tissue |
| `normal` | N, 2 | Offset (u, v) of the shading normal in the tangent plane |

`material.load_channels(path)` returns them as float32 arrays, with the corners and barycentric weights that anchor each splat. The file also holds `residual`, light that the model could not explain. It belongs to the studio and is off under any other light.

The frame of `normal` comes from the posed GNM mesh. For a splat on the triangle (v0, v1, v2) with weights b:

- N is the normalized blend of the three area-weighted vertex normals.
- T is v1 - v0 made perpendicular to N and normalized.
- B is N x T, so (T, B, N) is right-handed.
- The shading normal is normalize(N + u T + v B).

Splats of the outer cornea carry the studio's highlights. They get no material and opacity zero here. The wet coat of the eye behind them takes over. Its `coat_roughness` stops at 0.18, the sharpest highlight that splats of this size can show. A renderer with a real corneal surface can use a smoother value there.

## How the light reaches the splats

Each lamp gets a depth map of the flesh. Hair dims light by its density. The learned splats fit colors and not surfaces, so three things differ from a mesh:

- The axes of single splats are noisy. The normals start from an average over their neighbors and keep bending together during the fit.
- The splats of ears, neck and hairline are almost clear and lie several mm deep. They ask for light at the surface that the cameras see.
- An opaque core under the skin stops light from passing through the head. It starts below the seen tissue, because a real neck can be thinner than that of the rig.

Ears and neck belong to the hair part of the rig. They are told from hair by the color that the cameras see at each splat.

`render.picture` shades each splat at its center and is the reference. `render.deferred` shades each pixel. Its highlights are sharper, but it leaves dark cracks where surfaces overlap, as beside the nose and between the lips.

## What is measured and what is assumed

`--light camera` means that the light keeps its place in the picture while the head turns. Then every patch of skin is seen under many irradiances, and the photographs separate shading from albedo. `--light head` means that the light stays with the head. Then only highlights move, and the split rests on the priors.

The photographs never decide these:

- The scale between albedo and light. The median skin luminance is set to 0.33.
- The common tint of light and albedo. The light as a whole, lamps included, is held white, as the camera was balanced to it.
- `scatter`. It is a constant per tissue, because nothing was lit from behind. The backs of ears under long hair were not seen at all.
- Skin beside hair. The model lets a little too much light get lost in the hair, and the fit would turn ears and temples white to make up for it. So skin may be at most 1.4 times as light as most of it, with nearly the same hue. Moles and brows may be darker.
- `coat` against `specular` on dry skin. Both stay near the start value of the tissue.

Hair is the weakest part. Its splats are blurred strands, so most of the shine of the capture ends up in the residual, and hair looks duller under new lamps than in the studio. Nostrils are shallow, so a lamp from below lights them too much.
