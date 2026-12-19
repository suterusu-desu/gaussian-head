"""Bind a calibrated cloud in millimetres and fill regions exposed by articulation."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import torch

from ..volumetric.base_rig import (
    BaseAvatarState, OfficialGNMRig, PART_LIP_UPPER, PART_LIP_LOWER,
    PART_MOUTH_SOCK, PART_TEETH_UPPER, PART_TEETH_LOWER, PART_TONGUE,
)
from ..volumetric.train.data import SplitSpec, DEFAULT_NEUTRAL_CHECK
from ..volumetric.train.freespace import attach_to_gnm_mesh, separate_hair_ears_and_resample_skin
from .field_cloud import read_scene, write_npz
from .field_eyes import calibrate_field_eyes, globe_samples, lid_samples


def _boundary(F, group):
    seam = F[group[F].any(1) & ~group[F].all(1)]
    return np.unique(seam[~group[seam]])


def _unit(x):
    return x / np.maximum(1e-8, np.linalg.norm(x, axis=-1, keepdims=True))


def _sample(triangles, ids, n, rng):
    """Area-stratified surface samples with a separate sequence per facet."""
    a,b,c = triangles[ids].transpose(1,0,2)
    area = np.linalg.norm(np.cross(b-a,c-a),axis=1)
    if not len(area) or area.sum() < 1e-5:
        raise ValueError("Missing or degenerate anatomical faces")
    ends = np.floor(n * np.cumsum(area, dtype=np.float64)/area.astype(np.float64).sum() + rng.random()).astype(int)
    count = np.diff(ends, prepend=0)
    sel = np.repeat(np.arange(len(ids)), count)
    j = np.arange(n) - np.repeat(ends-count,count)
    u = np.sqrt((j+0.5)/count[sel])
    v = (j*0.61803398875+rng.random(len(count))[sel])%1.0
    return ids[sel], np.stack([1-u,(1-v)*u,u*v],1).astype('f')


def _project(p,W,K):
    v = p @ W[:3,:3].T + W[:3,3]
    uv = v @ K.T
    return uv[:,:2]/np.maximum(1e-6,uv[:,2:]),v[:,2]>0


def _inside(uv,polygon):
    """Odd-even fill of the projected aperture excludes overlying lip and lid pixels."""
    u,y=uv.T
    inside=np.zeros(len(uv),bool)
    x0,y0=polygon[-1]
    for x1,y1 in polygon:
        if abs(y1-y0)>1e-6:
            inside ^= ((y1>y)!=(y0>y)) & (u < x0+(y-y0)*((x1-x0)/(y1-y0)))
        x0,y0=x1,y1
    return inside


def _photo(p,W,K,image):
    """Subpixel projection. Invalid projections carry zero weight."""
    uv,valid=_project(p,W,K)
    u,y = uv.T
    h,w = image.shape[:2]
    ok = (u>=0)&(u<w-1)&(y>=0)&(y<h-1)&valid
    u,y = u.clip(0,w-1.001), y.clip(0,h-1.001)
    x0,y0 = u.astype(int), y.astype(int)
    dx,dy = (u-x0)[:,None], (y-y0)[:,None]
    rgb = ((1-dy)*((1-dx)*image[y0,x0]+dx*image[y0,x0+1])
           +dy*((1-dx)*image[y0+1,x0]+dx*image[y0+1,x0+1]))/255.
    return rgb.astype('f'),ok,uv


def _posed_views(captures,rig,faces,bary):
    """Sample open-mouth training cameras in their own fitted poses."""
    archive=[]
    for take in (2,3):
        with np.load(captures/f'fit{take}.npz') as data:
            W,K,u,xy = data['W'],data['K'], data['u'],data['xy']
            valid = SplitSpec.stereo_train(np.flatnonzero(data['valid']))
        if not len(valid):
            raise ValueError(f'No usable training views in fit{take}')
        images = np.load(captures/f'matte{take}.npy',mmap_mode='r')
        if len(images)!=len(W) or u.shape not in ((385,), (len(W),385)):
            raise ValueError(f'Mismatched stereo data in take {take}')
        if u.ndim==1:
            u = np.broadcast_to(u, (len(W),385))
        # Prefer nearly frontal views where the lips occlude less of the teeth.
        for j in valid[np.argsort(-W[valid,2,2])[:6]]:
            e=torch.tensor(u[j],dtype=torch.float32)
            V,_,_=rig.forward(e[:383],e[383:])
            p = (V.numpy()[rig.F_np[faces]]*bary[:,:,None]).sum(1)
            rgb,ok,uv = _photo(p,W[j],K if K.ndim==2 else K[j],images[j])
            inner_lip=xy[j,[78,191,80,81,82,13,312,311,310,415,308,324,318,402,317,14,87,178,88,95]]
            if not np.isfinite(inner_lip).all(): continue
            ok &= _inside(uv,inner_lip)
            # Ignore samples occluded by the opposite arch or by the tongue.
            # Samples are denser than pixels near the camera axis.
            depth = p @ W[j,2,:3] + W[j,2,3]
            valid_ids = np.flatnonzero(ok)
            ix,iy = np.rint(uv[valid_ids]).astype(int).T
            zbuf = np.full(images[j].shape[:2],np.inf)
            np.minimum.at(zbuf,(iy,ix),depth[valid_ids])
            ok[valid_ids] &= depth[valid_ids] <= zbuf[iy,ix] + 1.25
            rgb[~ok] = np.nan
            archive.append(rgb)
    if not archive:
        raise ValueError("No valid inner lip landmarks on open-mouth stereo frames")
    return np.stack(archive)


def _lid_radiance(points, color, lid, exterior, total, weight):
    """Fill hidden lining only from the same eye's measured external lid."""
    for right in (False, True):
        group = lid & ((points[:, 0] > 4.) == right)
        visible = group & exterior & (weight[:, 0] > .08)
        support = np.flatnonzero(visible)
        if len(support) < 3:
            raise ValueError("Insufficient visible lid support")
        color[visible] = total[visible] / weight[visible]
        unseen = group & ~visible
        neighbors = cKDTree(points[visible]).query(points[unseen], 3)[1]
        color[unseen] = np.median(color[support[neighbors]], axis=1)


def _tissue(rig, cloud, W, K, frames, captures):
    """Initialize hidden tissue with observations from the subject's own captures."""
    V,F = rig.V_rest_np,rig.F_np
    tri=V[F]
    part=rig.tri_part_np
    rng=np.random.default_rng(712)
    # Separate the observed lid surface from socket lining at the moving margin.
    rims = lid_samples(rig, rng)
    globes = globe_samples(rig, rng)
    # Initial footprint in mm. The optimizer subsequently fits all surfaces
    # and splits them according to measured raster-space gradient support.
    regions = [
        (2,np.isin(part,[PART_LIP_UPPER,PART_LIP_LOWER]),12002,.28,.18),
        (5,part==PART_MOUTH_SOCK,17051,.71,.69),
        (6,part==PART_TEETH_UPPER,15101,.44,.88),
        (7,part==PART_TEETH_LOWER,12184,.65,.84),
        (8,part==PART_TONGUE,11298,.58,.90),
    ]
    rows=[rims]
    for kind,group,n,radius,opacity in regions:
        if kind == 5:
            rows.append(globes)
        ids,w = _sample(tri,np.flatnonzero(group),n,rng)
        rows.append((ids,w,np.full(n,kind,'i4'),np.full(n,radius,'f'),np.full(n,opacity,'f')))
    face,bary,kind,size,opacity = [np.concatenate(x) for x in zip(*rows)]
    a,b,c=tri[face].transpose(1,0,2)
    normal=_unit(np.cross(b-a,c-a))
    tx=_unit(b-a)
    R=np.stack([tx,np.cross(normal,tx),normal],-1)
    q=Rotation.from_matrix(R).as_quat()[:,[3,0,1,2]].astype('f')
    x=(tri[face]*bary[:,:,None]).sum(1)
    outer_lid = (kind == 1) & rig.G["skin_exterior"][F[face]].all(1)
    x[outer_lid] -= .15 * normal[outer_lid]
    s=np.column_stack([size,size,.62*size])
    # Start with the local fitted radiance, used only as a fallback for grazing observations.
    idx=cKDTree(cloud['x']).query(x)[1]
    col=cloud['c'][idx].copy()
    upper=kind<5
    points=x[upper]
    eye=kind==3
    lid = kind[upper] == 1
    eye_ids=np.flatnonzero(eye[upper])
    eye_side=points[eye_ids,0]>4.
    val=np.zeros_like(points)
    tot=np.zeros_like(points[:,:1])
    valid=np.setdiff1d(np.arange(len(W)),DEFAULT_NEUTRAL_CHECK)
    for j in valid[np.argsort(-W[valid,2,2])[:10]]:
        observed=points.copy()
        cam=torch.tensor(-W[j,:3,:3].T@W[j,:3,3],dtype=torch.float32)
        for i,side in enumerate(('right','left')):
            ids=eye_ids[eye_side==i]
            # Invert the same apparent iris displacement used in the forward pass
            # when fetching the source radiance for a physical eye sample.
            shift=BaseAvatarState._corneal_refraction_shift(
                None,torch.from_numpy(points[ids]),rig.V_rest,cam,side)
            observed[ids]+=shift.numpy()
        rgb,ok,uv=_photo(observed,W[j],K[j],frames[j])
        for i,(up,lo) in enumerate(rig.eye_rims):
            ids=eye_ids[eye_side==i]
            outline,_=_project(V[np.r_[up,lo[::-1]]],W[j],K[j])
            ok[ids]&=_inside(uv[ids],outline)
            # A ray through the visible aperture measures the globe, never the socket wall.
            ok[lid] &= ~_inside(uv[lid], outline)
        wt=ok*(np.maximum(0.,-normal[upper]@W[j,2,:3])**6)
        val+=rgb*wt[:,None]
        tot+=wt[:,None]
    observed_color = (val + .12 * col[upper]) / (tot + .12)
    _lid_radiance(points, observed_color, lid, outer_lid[upper], val, tot)
    col[upper] = observed_color
    # Peripheral eyeball facets are occluded by the eyelids in the source.
    # Extrapolate from the bright visible sclera instead of baking lids into the iris.
    seen=tot[eye_ids,0]>.08
    sclera=col[eye][seen]
    if len(sclera)<50:
        raise ValueError("Insufficient eye aperture coverage in neutral cameras")
    brightness=sclera.mean(1)
    low,high=np.quantile(brightness,[.68,.92])
    col[eye_ids[~seen]]=np.median(sclera[(brightness>=low)&(brightness<=high)],0)

    hidden=~upper
    samples=_posed_views(captures,rig,face[hidden],bary[hidden])
    intensity=samples.mean(-1)
    for tag in (5,6,7,8):
        # Teeth become visible in the brighter frames, tongue and
        # inner mouth in darker ones. Reject occluding lip observations.
        select=kind[hidden]==tag
        tooth=tag in (6,7)
        lum=intensity[:,select]
        rgb=samples[:,select,:]
        metric=(lum-.7*(rgb[:,:,0]-rgb[:,:,2])) if tooth else -lum
        if not np.isfinite(metric).any():
            raise ValueError('Missing projected mouth pixels in calibrated stereo views')
        order=np.argsort(-np.nan_to_num(metric,nan=-np.inf),axis=0)
        best=np.take_along_axis(rgb,order[:3,:,None],axis=0)
        valid=np.isfinite(best).all(2)
        color=np.nansum(best,0)/np.maximum(1,valid.sum(0)[:,None])
        measured=color[valid.any(0)]
        median=np.median(measured,0)
        color[~valid.any(0)]=median
        col[kind==tag]=.7*color+.3*median
    return dict(x=x,q=q,s=s,o=opacity,c=col,H=np.zeros((len(x),15,3),'f'),
                face=face.astype('i4'),bary=bary,kind=kind)


@torch.no_grad()
def make_field(rig,cloud,W,K,frames,captures):
    """Keep the volumetric exterior unchanged. Refit only mobile regions."""
    V,F,G=rig.V_rest_np,rig.F_np,rig.G
    attach=attach_to_gnm_mesh(cloud['x'],V,F,G)
    tissue=_tissue(rig,cloud,W,K,frames,Path(captures))
    # Preserve the free hair, ears and neck outside the active skin volume.
    # The input order here differs from the output, whose mobile prefix
    # and rigid suffix are explicitly delimited by count.
    initial={k:cloud[k] for k in 'xqsocH'}
    initial.update(kind=np.zeros(len(cloud['x']),'i4'),face=attach['face'][:,0].astype('i4'),
                   bary=attach['bary'][:,0])
    merged={k:np.concatenate([initial[k],tissue[k]]) for k in initial}
    merged['rest']=V
    return separate_hair_ears_and_resample_skin(
        merged,F,G,_boundary(F,G['eye_sockets']),_boundary(F,G['mouth_sock']),W,K,frames)


def run_attach(ctx,scene,neutral,out,captures=None):
    out=Path(out)
    path=out/'field.npz'
    if path.exists():
        raise FileExistsError(path)
    rig=OfficialGNMRig(replace(ctx,rest_mesh=None),device='cpu')
    W,K,_,_,frames=read_scene(scene,neutral)
    rig, stats = calibrate_field_eyes(rig, W, K, captures or Path(scene).parent)
    print("Ocular attachment", stats, flush=True)
    with np.load(out/'cloud.npz') as data:
        cloud={k:data[k] for k in 'xqsocH'}
    field=make_field(rig,cloud,W,K,frames,captures or Path(scene).parent)
    write_npz(path,**field)
    print('Attached',len(field['x']),'mobile',int(field['count']),'skin',int(field['skin']),flush=True)
