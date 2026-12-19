"""Google GNM v4 prediction on a metric, independently solved scan.

The calibrated cameras own the rigid component. GNM optimizes nonrigid
expression and conjugate gaze, with the fitted neutral residual retained.
"""

from __future__ import annotations

import functools
import time
import numpy as np
import jax.numpy as jnp
import optax

from gnm import gnm_specs
from gnm.prediction import gnm_loader
from gnm.prediction.fitter import camera as fit_cam
from gnm.prediction.fitter import collection as col_mod
from gnm.prediction.fitter import correspondences as corr_mod
from gnm.prediction.fitter import first_order_fitter
from gnm.prediction.fitter import forward as fwd_mod
from gnm.prediction.fitter import landmarks as lm_mod
from gnm.prediction.fitter import optimizer as opt_mod
from gnm.prediction.fitter import parameter_container as pc_mod
from gnm.prediction.fitter import parameters as param_mod
from gnm.prediction.fitter import pending
from gnm.prediction.fitter import sampling as samp_mod
from gnm.prediction.fitter.losses import face_losses
from gnm.prediction.fitter.processors import landmark_weights
from gnm.prediction.fitter.scenarios import presets
from gnm.shape import gnm_jax, gnm_numpy, gnm_shape_specs
from gnm.shape.conversion.openxr import openxr_conversion

from ..fit import (
    cap_cam_to_gnm_w2c,
    cap_gaze_deg_to_gnm_rot4x3,
    compute_gnm_similarity_alignment,
    gnm_eye_rot_to_cap_gaze_deg,
    _export_openxr_linear_adapter,
)
from .prediction import segments


def alignment(model, subject, field):
    identity = subject["identity"].astype(np.float32)
    bind = np.asarray(
        model.vertex_positions_bind_pose(identity=identity, expression=np.zeros(383, np.float32)),
        dtype=np.float64,
    )
    scale, R, t, error = compute_gnm_similarity_alignment(bind, subject["v"] - subject["residual"])
    if not np.isfinite(error) or error > 0.001 or scale <= 0:
        raise ValueError(f"Wrong bind pose or units, max error {error} mm")
    rest = ((field["rest"].astype(np.float64) - t) / scale) @ R
    joints = np.asarray(model.joint_regressor, dtype=np.float64) @ rest
    print("metric scale", scale, "max bind error", error, flush=True)
    return identity, scale, R, t, (rest - bind).astype("f"), joints.astype("f")


def make_calibrated_forward(
    gnm_jnp: gnm_jax.GNM, rest_residual_m: np.ndarray, bind_joints_rest_m: np.ndarray, R_orth: np.ndarray
):
    """Forward operator in the calibrated head frame with the measured rest geometry."""
    res_j = jnp.asarray(rest_residual_m, dtype=jnp.float32)
    bj_j = jnp.asarray(bind_joints_rest_m, dtype=jnp.float32)
    # Conjugate eye-rotation mask: lock neck(0), head(1) to 0; zero eye torsion around capture Z!
    R_orth_j = jnp.asarray(R_orth, dtype=jnp.float32)

    def _forward(
        parameters: param_mod.FittingParameters, collection: col_mod.Collection
    ) -> fwd_mod.ForwardOutput:
        landmarks = pending.require(collection.landmarks, "collection.landmarks")
        resolved_corr = landmarks.correspondences
        gnm_params = pending.require(parameters.gnm, "parameters.gnm")
        camera = pending.require(parameters.camera, "parameters.camera")
        num_people, num_frames, _ = collection.batch_shape

        b_gnm = gnm_params.broadcast_to((num_people, num_frames, 1))
        eff_cam = camera.broadcast_to(collection.batch_shape)

        raw_rot = b_gnm.rotations.value  # (P, F, 1, 4, 3)
        # Keep neck & head locked at 0 (calibrated camera carries rigid head pose);
        # project eye rotations onto conjugate yaw/pitch (zero torsion around capture Z)
        eye_avg = 0.5 * (raw_rot[..., 2, :] + raw_rot[..., 3, :])
        w_cap = jnp.einsum("ij,...j->...i", R_orth_j, eye_avg)
        w_cap = w_cap.at[..., 2].set(0.0)
        w_cap = jnp.clip(w_cap, -0.75, 0.75)
        w_gnm = jnp.einsum("ji,...j->...i", R_orth_j, w_cap)
        rot_clean = jnp.zeros_like(raw_rot)
        rot_clean = rot_clean.at[..., 2, :].set(w_gnm)
        rot_clean = rot_clean.at[..., 3, :].set(w_gnm)

        id_val = b_gnm.identity.value
        # Keep expression within safe anatomical bounds
        expr_raw = b_gnm.expression.value
        expr_face = jnp.clip(expr_raw[..., :350], -3.5, 3.5)
        expr_tongue = jnp.clip(expr_raw[..., 350:382], -12.0, 12.0)
        expr_pupil = jnp.clip(expr_raw[..., 382:], -3.5, 3.5)
        expr_val = jnp.concatenate([expr_face, expr_tongue, expr_pupil], axis=-1)

        t_zero = jnp.zeros_like(b_gnm.translation.value)

        just_expr_v = gnm_jnp.vertex_positions_bind_pose(id_val, expr_val) + res_j
        bind_joints = jnp.broadcast_to(bj_j, just_expr_v.shape[:-2] + (4, 3))
        vertices_3d = gnm_jnp.vertex_positions_world(just_expr_v, bind_joints, rot_clean, t_zero)
        joint_transforms = gnm_jnp.joint_transforms_world(bind_joints, rot_clean, t_zero)

        lm_3d = resolved_corr.apply(vertices_3d)
        lm_2d = eff_cam.project(lm_3d)
        return fwd_mod.ForwardOutput(
            gnm_output=fwd_mod.GNMForwardOutput(
                vertices=jnp.asarray(vertices_3d),
                joint_transforms=jnp.asarray(joint_transforms),
                just_expression_vertices=jnp.asarray(just_expr_v),
            ),
            camera=eff_cam,
            landmarks_3d=jnp.asarray(lm_3d),
            landmarks_2d=jnp.asarray(lm_2d),
        )

    return _forward


def build_landmark_weights(
    glr_xy: np.ndarray, glr_sig: np.ndarray, lm_idx: np.ndarray, gnm_np: gnm_numpy.GNM, res: int = 720
) -> np.ndarray:
    """Precision-weighted 729-pt GLR-v4 weights emphasizing apertures, brows, teeth, tongue, & gaze."""
    # Downweight outer ear/parotid contour slightly so static scan contour differences never pull cheeks
    G = {name: np.asarray(gnm_np.vertex_group_mask(name), dtype=bool) for name in gnm_np.vertex_group_names}
    part_w = np.full(len(lm_idx), 0.35, dtype=np.float32)
    for grp, mult in (
        ("eyelid_shrinkwrap", 3.5),
        ("eye_sockets", 2.5),
        ("eye_interiors", 3.5),
        ("upper_lip", 2.5),
        ("lower_lip", 2.5),
        ("upper_teeth_and_gums", 3.0),
        ("lower_teeth_and_gums", 3.0),
        ("tongue", 2.5),
        ("left_eyebrow", 1.8),
        ("right_eyebrow", 1.8),
        ("nose_region", 1.0),
        ("left_cheek_region", 0.6),
        ("right_cheek_region", 0.6),
        ("ears", 0.0),
        ("left_parotid_region", 0.0),
        ("right_parotid_region", 0.0),
    ):
        if grp in G:
            m = G[grp][lm_idx]
            if mult == 0.0:
                part_w[m] = 0.0
            else:
                part_w[m] = np.maximum(part_w[m], mult)

    sig = np.clip(np.asarray(glr_sig, dtype=np.float32), 1.0, 20.0)
    w = (0.5 / (sig * sig)) * part_w
    # Zero out-of-frame or high-uncertainty landmarks
    in_frame = (
        np.isfinite(glr_xy[..., 0])
        & np.isfinite(glr_xy[..., 1])
        & (glr_xy[..., 0] >= 0.0)
        & (glr_xy[..., 0] < res)
        & (glr_xy[..., 1] >= 0.0)
        & (glr_xy[..., 1] < res)
        & (sig < 8.5)
    )
    return np.where(in_frame, w, 0.0).astype(np.float32)


def eval_lm_reproj(fwd_fn, params, coll) -> float:
    out = fwd_fn(params, coll)
    p2d = np.asarray(out.landmarks_2d)
    tgt = np.asarray(coll.landmarks.points)
    w = np.asarray(coll.landmarks.weights)
    d = np.linalg.norm(p2d - tgt, axis=-1)
    m = w > 1e-4
    return float(d[m].mean()) if m.any() else 0.0


def deploy(e, g, R, conv):
    e = e.copy()
    e[:, :350] = np.clip(e[:, :350], -3.5, 3.5)
    e[:, 350:382] = np.clip(e[:, 350:382], -12, 12)
    e[:, 382:] = np.clip(e[:, 382:], -3.5, 3.5)
    g = g.clip(-np.rad2deg(0.75), np.rad2deg(0.75)).astype("f")
    rot = cap_gaze_deg_to_gnm_rot4x3(g, R)
    w = np.asarray(
        conv.pca_to_openxr(e, left_eye_rotation=rot[:, 2], right_eye_rotation=rot[:, 3]), dtype="f"
    )
    assert np.isfinite(w).all() and w.shape == (len(e), 68)
    return dict(e=e, g=g, w=w)


def save(path, **values):
    tmp = path.with_suffix(".next.npz")
    np.savez(tmp, **values)
    tmp.replace(path)


def run(root, field, groups):
    t0 = time.perf_counter()
    tracks = root / "tracks"
    version = gnm_specs.GNMMajorVersion.V4
    m = gnm_loader.load_gnm_from_remote(gnm_numpy.GNM, version=version, variant=gnm_numpy.GNMVariant.HEAD)
    j = gnm_jax.GNM.from_gnm(m)
    conv = openxr_conversion.OpenXRConversion.from_remote(
        version=version, source=gnm_shape_specs.GNMRemoteSource.HTTP
    )
    identity, scale, R, t, res, joints = alignment(m, np.load(root / "subject.npz"), np.load(field))
    forward = make_calibrated_forward(j, res, joints, R)
    _export_openxr_linear_adapter(conv, m, scale, R, root / "openxr68_to_gnm383.npz")
    al = np.load(root / "aligned.npz")
    scene = np.load(root / "scene.npz")
    glr = np.load(root / "glr729_landmarks.npz")
    lm = glr["landmark_indices"].astype(np.int32)
    corr = corr_mod.LandmarkCorrespondences.create(indices=lm)
    K = scene["K"][0].astype("f")
    losses = face_losses.build_face_loss(gnm_np=m)
    if groups is None:
        raise ValueError("Supply --vertex-groups-dir from the GNM prediction package")
    lid = np.load(groups / "eyelid_keepabove.npz")["eyelid_keepabove"][lm] > 0.5
    brow = np.logical_or.reduce(
        [
            m.vertex_group_mask(name)[lm]
            for name in ("left_brow_region", "middle_brow_region", "right_brow_region")
        ]
    )
    if lid.sum() != 76:
        raise ValueError("Landmark indices do not match the GNM v4 eyelid group")
    if not all((tracks / f"stereo{k}.npz").is_file() for k in range(1, 5)):
        held(root, tracks, glr, lm, corr, m, j, identity, scale, R, t, losses, forward, conv)
    for take, a, b in segments():
        path = tracks / f"temporal{take}.npz"
        if path.exists():
            continue
        n = b - a
        xy = glr["dyn_xy"][a:b]
        e0, g0 = al["e"][a:b].astype("f"), al["look"][a:b].astype("f")
        init = np.load(tracks / f"gmr{take}.npz")
        keyframes, estimates = init["keyframes"], init["gmr"]
        e1 = np.stack([np.interp(np.arange(n), keyframes, col) for col in estimates.T], axis=1).astype("f")
        print("GMR", take, len(keyframes), round(time.perf_counter() - t0, 1), flush=True)
        pts = xy[None, :, None]
        wt = build_landmark_weights(pts, glr["dyn_sig"][a:b][None, :, None], lm, m)
        # Eye socket and shrinkwrap masks contain none of GLR's 729 samples.
        # Preserve precision and in-frame gating, increase local weight at the actual tracked margins.
        wt[..., lid] *= 6.0
        wt[..., brow] *= 2.5
        coll = col_mod.Collection.create(
            landmarks=lm_mod.Landmarks.create(points=pts, correspondences=corr, weights=wt)
        )
        cam = fit_cam.Camera.from_opencv(
            intrinsic_matrix=np.broadcast_to(K, (1, n, 1, 3, 3)).copy(),
            world_to_camera=cap_cam_to_gnm_w2c(al["W"][a:b], scale, R, t)[None, :, None],
            image_size=(720, 720),
            optimize_rotation=False,
            optimize_position=False,
            optimize_focal_length=False,
            sharing=pc_mod.ParameterSharing.PER_FRAME_VIEW,
        )
        p = param_mod.GNMParameters.default(
            j,
            num_people=1,
            num_frames=n,
            optimize_identity=False,
            optimize_expression=True,
            optimize_rotations=True,
            optimize_translation=False,
        )
        p = p.replace(
            identity=p.identity.replace(value=jnp.asarray(identity[None, None, None])),
            expression=p.expression.replace(value=jnp.asarray(e0[None, :, None])),
            rotations=p.rotations.replace(
                value=jnp.asarray(cap_gaze_deg_to_gnm_rot4x3(g0, R)[None, :, None])
            ),
        )
        coll, params = landmark_weights.OutOfFrameWeightsProcessor().process(
            coll, param_mod.FittingParameters(gnm=p, camera=cam)
        )
        before = eval_lm_reproj(forward, params, coll)
        params = params.replace(
            gnm=p.replace(
                expression=p.expression.replace(value=jnp.asarray((0.45 * e1 + 0.55 * e0)[None, :, None]))
            )
        )
        # Overlap protects short motions that cross minibatch boundaries.
        stage = opt_mod.StageConfig(
            name="temporal",
            num_steps=650,
            learning_rate=presets.warmup_cosine_schedule(650),
            optimizer=functools.partial(optax.adam, b1=0.95, b2=0.99),
            early_stopping=False,
            sampler=samp_mod.ChunkSampler(chunk_size=65, overlap=5, freeze_overlap=True),
            overrides={
                "gnm.identity.optimize": False,
                "gnm.translation.optimize": False,
                "gnm.expression.optimize": True,
                "gnm.rotations.optimize": True,
            },
        )
        _, fit = first_order_fitter.FirstOrderFitter(
            stages=(stage,), forward_fn=forward, losses=losses, verbose=False
        ).process(coll, params)
        after = eval_lm_reproj(forward, fit, coll)
        e = np.asarray(fit.gnm.expression.value[0, :, 0], dtype="f")
        g = gnm_eye_rot_to_cap_gaze_deg(np.asarray(fit.gnm.rotations.value[0, :, 0]), R)
        assert np.isfinite(e).all() and np.isfinite(g).all()
        save(
            path,
            raw_e=e,
            raw_g=g,
            errors=[before, after],
            keyframes=keyframes,
            gmr=estimates,
            **deploy(e, g, R, conv),
        )
        print("Fitted", take, n, before, after, round(time.perf_counter() - t0, 1), flush=True)


def held(
    root, tracks, glr, lm_idx, corr, gnm_np, gnm_jnp, id_c, scale_mm, R_orth, t_cap, all_losses, fwd_fn, conv
):
    # Three independent holds share expression across views. Gaze has one pose per frame.
    for k, label in ((1, "Blink"), (2, "Grin"), (3, "AA")):
        tk = time.time()
        fk = np.load(root / f"fit{k}.npz")
        ok_mask = (fk["valid"] > 0) & glr[f"stereo{k}_ok"]
        v_ids = np.flatnonzero(ok_mask)
        U = len(v_ids)
        e_gmr = np.load(tracks / f"initial{k}.npz")["estimate"]
        e_seed = fk["u"][:383].astype(np.float32)
        g_seed = fk["u"][383:].astype(np.float32)
        # Blend GMR-v4 + seed warm-start (50/50 for safe basin of attraction)
        e_init = 0.5 * e_gmr + 0.5 * e_seed

        pts = glr[f"stereo{k}_xy"][v_ids][None, None]  # (1, 1, U, 729, 2)
        sigs = glr[f"stereo{k}_sig"][v_ids][None, None]
        wts = build_landmark_weights(pts, sigs, lm_idx, gnm_np, res=720)
        W_gnm = cap_cam_to_gnm_w2c(fk["W"][v_ids], scale_mm, R_orth, t_cap)[None, None]  # (1, 1, U, 4, 4)
        K_rep = np.broadcast_to(fk["K"].astype(np.float32), (1, 1, U, 3, 3)).copy()

        coll = col_mod.Collection.create(
            landmarks=lm_mod.Landmarks.create(points=pts, correspondences=corr, weights=wts)
        )
        cam = fit_cam.Camera.from_opencv(
            intrinsic_matrix=K_rep,
            world_to_camera=W_gnm,
            image_size=(720, 720),
            optimize_rotation=False,
            optimize_position=False,
            optimize_focal_length=False,
            sharing=pc_mod.ParameterSharing.PER_VIEW,
        )
        gnm_p = param_mod.GNMParameters.default(
            gnm_jnp,
            num_people=1,
            num_frames=1,
            optimize_identity=False,
            optimize_expression=True,
            optimize_rotations=True,
            optimize_translation=False,
        )
        gnm_p = gnm_p.replace(
            identity=gnm_p.identity.replace(value=jnp.asarray(id_c[None, None, None])),
            expression=gnm_p.expression.replace(value=jnp.asarray(e_init[None, None, None])),
            rotations=gnm_p.rotations.replace(
                value=jnp.asarray(cap_gaze_deg_to_gnm_rot4x3(g_seed, R_orth)[None, None, None])
            ),
        )
        params = param_mod.FittingParameters(gnm=gnm_p, camera=cam)
        coll, params = landmark_weights.OutOfFrameWeightsProcessor().process(coll, params)

        # Measure seed baseline error
        p_seed = params.replace(
            gnm=params.gnm.replace(
                expression=params.gnm.expression.replace(value=jnp.asarray(e_seed[None, None, None]))
            )
        )
        err_before = eval_lm_reproj(fwd_fn, p_seed, coll)

        stage = opt_mod.StageConfig(
            name=f"stereo_{k}_multiview",
            num_steps=700,
            learning_rate=presets.warmup_cosine_schedule(700),
            optimizer=functools.partial(optax.adam, b1=0.95, b2=0.99),
            early_stopping=False,
            disabled_terms=presets.TEMPORAL_TERM_NAMES,
            overrides={
                "gnm.identity.optimize": False,
                "gnm.translation.optimize": False,
                "gnm.expression.optimize": True,
                "gnm.rotations.optimize": (k != 1),  # Eyes closed on Blink (k=1) -> keep gaze centered
            },
        )
        fitter = first_order_fitter.FirstOrderFitter(
            stages=(stage,),
            forward_fn=fwd_fn,
            losses=all_losses,
            verbose=False,
        )
        _, fitted = fitter.process(coll, params)
        err_after = eval_lm_reproj(fwd_fn, fitted, coll)
        e_out = np.asarray(fitted.gnm.expression.value[0, 0, 0], dtype=np.float32)
        g_out = gnm_eye_rot_to_cap_gaze_deg(np.asarray(fitted.gnm.rotations.value[0, 0, 0]), R_orth)
        e = e_out.reshape(1, 383)
        g = g_out.reshape(1, 2)
        save(
            tracks / f"stereo{k}.npz",
            raw_e=e,
            raw_g=g,
            errors=[err_before, err_after],
            **deploy(e, g, R_orth, conv),
        )
        print(
            f"  [Stereo {k} {label:6s} ({U} views)] GLR-v4 reproj: seed={err_before:.2f}px -> GNM-v4={err_after:.2f}px | "
            f"gaze={g_out.round(1).tolist()} ({time.time() - tk:.1f}s)",
            flush=True,
        )

    # -----------------------------------------------------------------------
    # 2. Fit Stereo 4 (Gaze Up, per-frame multi-view sequence)
    # -----------------------------------------------------------------------
    tk = time.time()
    f4 = np.load(root / "fit4.npz")
    ok4 = (f4["valid"] > 0) & glr["stereo4_ok"]
    v4_ids = np.flatnonzero(ok4)
    F4 = len(v4_ids)
    pts4 = glr["stereo4_xy"][v4_ids][None, :, None]  # (1, F4, 1, 729, 2)
    sigs4 = glr["stereo4_sig"][v4_ids][None, :, None]
    wts4 = build_landmark_weights(pts4, sigs4, lm_idx, gnm_np, res=720)
    W4_gnm = cap_cam_to_gnm_w2c(f4["W"][v4_ids], scale_mm, R_orth, t_cap)[None, :, None]
    K4_rep = np.broadcast_to(f4["K"].astype(np.float32), (1, F4, 1, 3, 3)).copy()
    e4_seed = f4["u"][v4_ids, :383].astype(np.float32)
    g4_seed = f4["u"][v4_ids, 383:].astype(np.float32)

    coll4 = col_mod.Collection.create(
        landmarks=lm_mod.Landmarks.create(points=pts4, correspondences=corr, weights=wts4)
    )
    cam4 = fit_cam.Camera.from_opencv(
        intrinsic_matrix=K4_rep,
        world_to_camera=W4_gnm,
        image_size=(720, 720),
        optimize_rotation=False,
        optimize_position=False,
        optimize_focal_length=False,
        sharing=pc_mod.ParameterSharing.PER_FRAME_VIEW,
    )
    gnm_p4 = param_mod.GNMParameters.default(
        gnm_jnp,
        num_people=1,
        num_frames=F4,
        optimize_identity=False,
        optimize_expression=True,
        optimize_rotations=True,
        optimize_translation=False,
    )
    gnm_p4 = gnm_p4.replace(
        identity=gnm_p4.identity.replace(value=jnp.asarray(id_c[None, None, None])),
        expression=gnm_p4.expression.replace(value=jnp.asarray(e4_seed[None, :, None])),
        rotations=gnm_p4.rotations.replace(
            value=jnp.asarray(cap_gaze_deg_to_gnm_rot4x3(g4_seed, R_orth)[None, :, None])
        ),
    )
    params4 = param_mod.FittingParameters(gnm=gnm_p4, camera=cam4)
    coll4, params4 = landmark_weights.OutOfFrameWeightsProcessor().process(coll4, params4)
    err4_before = eval_lm_reproj(fwd_fn, params4, coll4)

    stage4 = opt_mod.StageConfig(
        name="stereo_4_gaze",
        num_steps=600,
        learning_rate=presets.warmup_cosine_schedule(600),
        optimizer=functools.partial(optax.adam, b1=0.95, b2=0.99),
        early_stopping=False,
        disabled_terms=presets.TEMPORAL_TERM_NAMES,
        overrides={
            "gnm.identity.optimize": False,
            "gnm.translation.optimize": False,
            "gnm.expression.optimize": True,
            "gnm.rotations.optimize": True,
        },
    )
    _, fitted4 = first_order_fitter.FirstOrderFitter(
        stages=(stage4,),
        forward_fn=fwd_fn,
        losses=all_losses,
        verbose=False,
    ).process(coll4, params4)
    err4_after = eval_lm_reproj(fwd_fn, fitted4, coll4)
    s4_e_full = f4["u"][:, :383].astype(np.float32).copy()
    s4_g_full = f4["u"][:, 383:].astype(np.float32).copy()
    s4_e_full[v4_ids] = np.asarray(fitted4.gnm.expression.value[0, :, 0], dtype=np.float32)
    s4_g_full[v4_ids] = gnm_eye_rot_to_cap_gaze_deg(np.asarray(fitted4.gnm.rotations.value[0, :, 0]), R_orth)
    save(
        tracks / "stereo4.npz",
        raw_e=s4_e_full,
        raw_g=s4_g_full,
        errors=[err4_before, err4_after],
        **deploy(s4_e_full, s4_g_full, R_orth, conv),
    )
    print("gaze", F4, err4_before, err4_after, flush=True)
