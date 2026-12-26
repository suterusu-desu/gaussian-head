"""Restore a complete volumetric checkpoint and mount all configured modules and extensions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .context import AssetContext
from .eyelids import (
    Flow,
    Fringe,
    Lamina,
    Pin,
    Rim,
    Span,
    Strand,
    Tension,
    mount_palpebral,
)
from .material import Material, install_hair_sh
from .optics import (
    Prism,
    RestLight,
    Sky,
    Stroma,
    attach_lens,
    mount_incident,
    mount_pigment,
    mount_pupil_light,
    mount_scatter,
    mount_window,
    upgrade_ocular,
)
from .oral import (
    Cavity,
    ColorFinish,
    ContactFinish,
    EnamelFinish,
    IrradianceFinish,
    OcclusalFinish,
    OpticFinish,
    SublingualFinish,
    VermilionFinish,
)
from .response import Articulate, Dental, Refined, Response
from .skin_neck import (
    Cast,
    Recovery,
    install_auricle,
    install_cervical,
    install_jowl,
    install_strain,
    install_surface,
)


def _extract_enamel_hashes(spec: dict[str, Any]) -> dict[str, str | None]:
    """Walk the nested enamel extension spec to extract data archive SHA-256 digests."""
    out: dict[str, str | None] = {"plate": None, "dye": None, "oral_calibration": None}
    cur: Any = spec
    while isinstance(cur, dict):
        name = cur.get("name")
        if name == "plate" and isinstance(cur.get("sha256"), str):
            out["plate"] = cur["sha256"]
        if name == "dye":
            if isinstance(cur.get("sha256"), str):
                out["dye"] = cur["sha256"]
            if isinstance(cur.get("plate"), dict):
                out["plate"] = cur["plate"].get("sha256")
        if isinstance(cur.get("dye"), dict):
            dye = cur["dye"]
            if isinstance(dye.get("sha256"), str):
                out["dye"] = dye["sha256"]
            if isinstance(dye.get("plate"), dict):
                out["plate"] = dye["plate"].get("sha256")
        files = cur.get("files")
        if isinstance(files, dict) and "oral-calibration.npz" in files:
            out["oral_calibration"] = files["oral-calibration.npz"]
        cur = cur.get("parent")
    return out


def _resolve_span_paths(ctx: AssetContext, span_spec: dict[str, str]):
    """Resolve the 4 ocular span archives using checkpoint hints or calibration map."""
    def pick(logical_key: str, suffix: str):
        hint = None
        expected_sha = None
        for rel_key, sha in span_spec.items():
            if rel_key.endswith(suffix):
                hint = f"ocular/{rel_key}"
                expected_sha = sha
                break
        path = ctx.resolve_calibration(logical_key, *( [hint] if hint else [] ))
        assert path is not None
        ctx.check_hash(path, expected_sha, label=logical_key)
        return path

    sheets = pick("ocular_sheets", "-sheets.npz")
    contact = pick("ocular_contact", "-contact.npz")
    domain = pick("ocular_domain", "coverage-domain.npz")
    novelty = pick("ocular_novelty", "novelty.npz")
    return sheets, novelty, contact, domain


def _attach_extensions(net, spec: dict[str, Any], weights: dict[str, torch.Tensor]) -> None:
    A = net.A
    ctx = A.ctx
    net.fmt["extensions"] = spec

    if spec.get("cavity"):
        net.cavity = Cavity(A)

    if spec.get("sky"):
        if not net.fmt.get("angular_integral"):
            raise ValueError("Missing directional radiance")
        net.reflection.sky = Sky(net.reflection.spectrum)

    if spec.get("prism"):
        if not spec.get("sky"):
            raise ValueError("Calibrated sky required")
        net.reflection.prism = Prism(net.reflection.spectrum)

    if spec.get("stroma"):
        z = spec["stroma"]
        if not spec.get("sky"):
            raise ValueError("The optical calibration requires measured illumination")
        prior = weights["reflection.stroma.guide"]
        if not torch.equal(prior, weights["reflection.pigment.measured"]):
            raise ValueError("Unexpected stroma guide")
        net.reflection.stroma = Stroma(prior, weights["reflection.stroma.chart"], z["mode"]).to(A.x.device)

    if spec.get("opal"):
        from .sclera import Opal

        if not spec.get("stroma"):
            raise ValueError("Scleral calibration requires a measured stroma")
        opt = spec["opal"]
        net.reflection.stroma.opal = Opal(opt["kind"], opt["blend"]).to(A.x.device)

    if spec.get("buccal"):
        from .cheek import CheekContact

        net.buccal = CheekContact(A, wide=bool(spec.get("deep_cheek")))

    if spec.get("relief"):
        from .relief import Relief

        if not spec.get("recovery"):
            raise ValueError("Skin relief requires a recovery field")
        table = [(k, v) for k, v in spec["relief"].items() if k.endswith(".npz")]
        if len(table) != 1 or Path(table[0][0]).name != table[0][0] or not table[0][1]:
            raise ValueError("Expected a single calibrated skin basis and digest")
        name, digest = table[0]
        path = ctx.resolve_calibration("skin_relief", f"ocular/dermis/{name}")
        ctx.check_hash(path, digest, label="skin_relief")
        net.relief = Relief(A, path)

    if spec.get("lash_guard"):
        if spec.get("pin"):
            net.lash_guard = Pin(net)
        else:
            net.lash_guard = Fringe(net)

    if spec.get("recovery"):
        rec_path = ctx.resolve_calibration("skin_recovery", "measure/rotation/likeness/material.npz")
        assert rec_path is not None
        ctx.check_hash(rec_path, spec["recovery"] if isinstance(spec["recovery"], str) else None, label="skin_recovery")
        net.recovery = Recovery(A, rec_path)

    if spec.get("cast"):
        if not spec.get("recovery"):
            raise ValueError("Cervical cast requires skin recovery")
        cast_path = ctx.resolve_calibration("neck_cast", "measure/rotation/likeness/cast.npz")
        assert cast_path is not None
        expected_cast = spec["cast"].get("cast.npz") if isinstance(spec["cast"], dict) else None
        ctx.check_hash(cast_path, expected_cast, label="neck_cast")
        net.cast = Cast(A, cast_path)

    if spec.get("tension"):
        if {"flow", "span", "contour"}.intersection(spec):
            raise ValueError("Multiple lid controllers")
        ten = spec["tension"]
        sheets, novelty, contact, domain = _resolve_span_paths(ctx, ten["span"])
        pitch_path = ctx.resolve_calibration("ocular_pitch")
        assert pitch_path is not None
        ctx.check_hash(pitch_path, ten.get("pitch"), label="ocular_pitch")
        net.planes = Tension(net, sheets, novelty, contact, domain, pitch_path)
    elif spec.get("flow"):
        if spec.get("span") or spec.get("contour"):
            raise ValueError("Double lid correction")
        fl = spec["flow"]
        sheets, novelty, contact, domain = _resolve_span_paths(ctx, fl["span"])
        pitch_path = ctx.resolve_calibration("ocular_pitch")
        assert pitch_path is not None
        ctx.check_hash(pitch_path, fl.get("pitch"), label="ocular_pitch")
        net.planes = Flow(net, sheets, novelty, contact, domain, pitch_path)
    elif spec.get("span"):
        if spec.get("contour"):
            raise ValueError("Multiple lid controllers")
        sheets, novelty, contact, domain = _resolve_span_paths(ctx, spec["span"])
        net.planes = Span(net, sheets, novelty, contact, domain)

    if spec.get("lamina"):
        net.lamina = Lamina(net, mode=spec["lamina"])

    if spec.get("strand"):
        if not spec.get("tension"):
            raise ValueError("Strand requires tension lid controller")
        net.strands = Strand(net)

    if spec.get("rest_light"):
        k = spec["rest_light"]
        src_tag = str(k["source"])
        if not src_tag.isalnum():
            raise ValueError("Invalid rest_light tag")
        rest_path = ctx.resolve_calibration("ocular_rest_light", f"ocular/wet/rest-{src_tag}.npz")
        assert rest_path is not None
        ctx.check_hash(rest_path, k.get("sha256"), label="ocular_rest_light")
        if not torch.equal(net.reflection.idx, net.A.globe):
            raise ValueError("Carrier mismatch")
        net.reflection.rest_light = RestLight(net, path=rest_path, amount=float(k["amount"]))

    if spec.get("margin_limit"):
        net.wet_rim = Rim(net, amount=float(spec["margin_limit"]))

    if spec.get("enamel"):
        enamel_spec = spec["enamel"]
        name = enamel_spec["name"]
        hashes = _extract_enamel_hashes(enamel_spec)
        plate_path = ctx.resolve_calibration("enamel_plate", "audit/arch16/plate-runtime.npz")
        assert plate_path is not None
        ctx.check_hash(plate_path, hashes["plate"], label="enamel_plate")

        if name == "plate":
            net.enamel_finish = EnamelFinish(A, plate_path)
        else:
            dye_path = ctx.resolve_calibration("enamel_dye", "audit/arch16/dye.npz")
            assert dye_path is not None
            ctx.check_hash(dye_path, hashes["dye"], label="enamel_dye")

            if name == "dye":
                net.enamel_finish = ColorFinish(A, plate_path, dye_path)
            elif name in ("lining", "contact", "tongueroll"):
                net.enamel_finish = ContactFinish(A, plate_path, dye_path, upper=name != "tongueroll", lower=name != "lining")
            elif name in ("optics", "bounded", "seam"):
                net.enamel_finish = OpticFinish(A, plate_path, dye_path, upper=name != "seam", lower=name == "optics", cheek=True, seam=True, tip=True)
            elif name in ("slitplus", "rollplus"):
                net.enamel_finish = IrradianceFinish(A, plate_path, dye_path, upper=True, lower=name == "rollplus", cheek=True, seam=True, tip=True)
            elif name == "vermilion":
                net.enamel_finish = VermilionFinish(A, plate_path, dye_path, upper=True, lower=False, cheek=True, seam=True, tip=True)
            elif name == "occlusal":
                net.enamel_finish = OcclusalFinish(A, plate_path, dye_path, upper=True, lower=False, cheek=True, seam=True, tip=True)
            elif name in ("sublingual", "subtle", "tension", "mucosa"):
                from .lining import MucosaFinish, TensionFinish
                cal_path = ctx.resolve_calibration("oral_calibration", "audit/arch22/oral-calibration.npz")
                assert cal_path is not None
                ctx.check_hash(cal_path, hashes["oral_calibration"], label="oral_calibration")
                finish = {"tension": TensionFinish, "mucosa": MucosaFinish}.get(name, SublingualFinish)
                net.enamel_finish = finish(
                    A,
                    plate_path,
                    dye_path,
                    cal_path,
                    upper=True,
                    lower=False,
                    cheek=True,
                    seam=True,
                    tip=True,
                    pigment=name != "subtle",
                )
            else:
                raise ValueError(f"Unsupported enamel finish variant: {name!r}")


def restore_volumetric_model(
    ctx: AssetContext,
    checkpoint_path: str | Path | None = None,
    device: torch.device | str = "cuda",
):
    """Load a full volumetric checkpoint, mount every configured submodule, and load weights strictly."""
    ckpt_file = Path(checkpoint_path) if checkpoint_path is not None else ctx.checkpoint
    if ckpt_file is None:
        raise ValueError("checkpoint_path must be provided or configured in AssetContext.checkpoint")
    dev = torch.device(device)
    cfg = torch.load(ckpt_file, map_location=dev, weights_only=True)
    mcfg = cfg["model"]
    weights = cfg["weights"]

    a = Material(ctx, source=mcfg["source"], device=dev)
    if mcfg.get("dental"):
        resp = Dental(a, compact=mcfg["compact"])
    elif mcfg.get("articulate"):
        resp = Articulate(a, compact=mcfg["compact"])
    elif mcfg.get("refined"):
        resp = Refined(a, compact=mcfg["compact"])
    else:
        resp = Response(a, compact=mcfg["compact"])

    if "shared_skin" in mcfg:
        from .shared_skin import attach

        if not isinstance(resp, Refined) or mcfg["shared_skin"].get("version") not in (1, 2):
            raise ValueError("Unsupported shared skin checkpoint")
        attach(resp, state=weights, version=mcfg["shared_skin"]["version"])
        if resp.fmt["shared_skin"] != mcfg["shared_skin"]:
            raise ValueError("Shared skin layout mismatch")
    if mcfg.get("aperture"):
        resp.edge_control()
    if mcfg.get("lens"):
        attach_lens(resp)
    if mcfg.get("ocular_photometry"):
        upgrade_ocular(resp)
    if mcfg.get("window"):
        mount_window(resp)
    if mcfg.get("palpebral"):
        mount_palpebral(resp, mcfg["palpebral"])
    if mcfg.get("pigment"):
        mount_pigment(resp)
    if mcfg.get("angular_integral"):
        mount_incident(resp)
    if mcfg.get("scatter"):
        mount_scatter(resp)
    if mcfg.get("pupil_light"):
        mount_pupil_light(resp)
    if mcfg.get("exposure_limit"):
        resp.opening = Rim(resp, amount=float(mcfg["exposure_limit"]))
        resp.fmt["exposure_limit"] = mcfg["exposure_limit"]
    if mcfg.get("finish"):
        install_surface(resp, mcfg["finish"])
    if mcfg.get("strain"):
        install_strain(resp, mcfg["strain"])
    if mcfg.get("jaw_material"):
        install_jowl(resp, mcfg["jaw_material"])
    if mcfg.get("cervical"):
        install_cervical(resp, mcfg["cervical"])
    if mcfg.get("hair_sh"):
        install_hair_sh(resp, mcfg["hair_sh"], weights)
    if mcfg.get("extensions"):
        _attach_extensions(resp, mcfg["extensions"], weights)

    resp.load_state_dict(weights, strict=True)

    ext = mcfg.get("extensions") or {}
    if ext.get("auricle"):
        if ext.get("pinna"):
            raise ValueError("Unexpected dual auricle/pinna configuration")
        install_auricle(resp)

    return resp
