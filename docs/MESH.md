# Mesh tools

`gaussian_head.mesh` turns the same capture into an ordinary mesh. You get the [GNM Head](https://github.com/google/GNM) topology fitted to one person, with skin relief, color maps, eye and lip materials, brows, lashes and refitted expressions, ready to assemble and render in Blender.

This half is a workshop, not a pipeline. There is no single command and no sample data yet. Each tool reads files that an earlier one wrote and stops when they do not match. If you want a result with the least effort, [build the splat head](WALKTHROUGH.md) first. Most of the tools below measure from it.

## Install

```sh
uv pip install -e ../gaussian-capture -e ".[mesh]"
```

Add `-e ../gaussian-hair` and the `hair` extra to work with scalp hair. Rendering needs Blender. Run a tool as a module, for example `python -m gaussian_head.mesh.bake --help`.

## Fit the head

These are Python functions that take arrays, so they work with any calibrated capture.

| Module | What it does |
| --- | --- |
| [`joint_ba`](../gaussian_head/mesh/joint_ba.py) | Solves the cameras and the head together. The known size of a face settles how far away a long lens was. Also levels the head and carries splats over to the new cameras. |
| [`head_fit`](../gaussian_head/mesh/head_fit.py) | Fits the neutral head to landmarks in many views, the skin of a splat cloud and the outline of the face, then follows the remaining surface detail. |
| [`guide_fit`](../gaussian_head/mesh/guide_fit.py), [`curve_fit`](../gaussian_head/mesh/curve_fit.py), [`lid_fit`](../gaussian_head/mesh/lid_fit.py), [`face_shape`](../gaussian_head/mesh/face_shape.py) | Shape particular regions by measured surfaces and traced lines. |

## Measure shape and color

| Command | Reads | Writes |
| --- | --- | --- |
| [`oracle`](../gaussian_head/mesh/oracle.py) | a splat head, its cameras and a list of poses | depth, normals and color from every camera |
| [`rig`](../gaussian_head/mesh/rig.py) | the splat head, GNM's control mapper and those measurements | the posed control mesh, checked for contact |
| [`surface`](../gaussian_head/mesh/surface.py) | a control mesh | a smooth, subdivided mesh with texture coordinates |
| [`measure`](../gaussian_head/mesh/measure.py), then [`relief`](../gaussian_head/mesh/relief.py) | the mesh and the measurements | fine shape as displacement, checked in views it was not fitted to |
| [`photos`](../gaussian_head/mesh/photos.py) | the capture and close-up photographs | the photographs lined up with the mesh |
| [`materials`](../gaussian_head/mesh/materials.py), then [`bake`](../gaussian_head/mesh/bake.py) | the mesh, photographs and relief | color, roughness, normal and displacement maps |

Photographs mix skin color with studio light. Two modules separate them.

- [`albedo_solve`](../gaussian_head/mesh/albedo_solve.py) uses the turntable itself. The light stays with the camera while the head turns, so the two can be solved apart.
- [`takelight`](../gaussian_head/mesh/takelight.py) checks the answer by rendering the head in the light of a clip it has not seen, then corrects the skin color from training clips.

## Add brows, lashes and expressions

| Command | What it does |
| --- | --- |
| [`fibers`](../gaussian_head/mesh/fibers.py), then [`fiber_finish`](../gaussian_head/mesh/fiber_finish.py) | Places brows, lashes and stubble where the photographs show them, then reshapes them along the photographed hairs. |
| [`refine`](../gaussian_head/mesh/refine.py) | Rebuilds the expressions and the separate jaw, lid and gaze controls on the finished neutral. |
| [`rig_qa`](../gaussian_head/mesh/rig_qa.py) | Looks for folds and intersections in the posed mesh. |

The look of the materials lives in [`skin_optics`](../gaussian_head/mesh/skin_optics.py), [`iris`](../gaussian_head/mesh/iris.py), [`native_film`](../gaussian_head/mesh/native_film.py) (tears and saliva) and [`strain_wrinkles`](../gaussian_head/mesh/strain_wrinkles.py), which deepens fine wrinkles where the skin is squeezed.

## Assemble, render and compare

- [`studio`](../gaussian_head/mesh/studio.py) has three commands. `assemble` builds the `.blend` file, `verify` reopens it and checks it, and `render` takes pictures from the capture's own cameras.
- [`plates`](../gaussian_head/mesh/plates.py) puts renders beside the photographs without rescaling them.
- [`motion`](../gaussian_head/mesh/motion.py) makes a pose book and a review film.

## Conventions

Everything is in millimetres, with +Y down and the face looking toward -Z. Set `GAUSSIAN_HEAD_RUNTIME_LEASE` only if you share one graphics card between programs and have a script that hands out turns. Leave it unset otherwise.
