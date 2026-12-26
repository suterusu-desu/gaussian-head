"""Degenerate held-sweep pairs and independent reconstruction acceptance checks."""

from types import SimpleNamespace

import pytest

from gaussian_head_actor.raw.tracking_sfm import bundle


class Stub:
    def __init__(self, rows):
        self.rows = iter(rows)
        self.seeds = []
        self.updated = False

    def IncrementalPipelineOptions(self):
        return SimpleNamespace(mapper=SimpleNamespace())

    def incremental_mapping(self, db, images, dst, *, options):
        assert not options.ba_use_gpu
        self.seeds.append((options.init_image_id1, options.init_image_id2, options.ba_refine_focal_length))
        views, points = next(self.rows)
        if not views:
            return {}
        return {0: SimpleNamespace(num_reg_images=lambda: views, num_points3D=lambda: points,
                                   update_point_3d_errors=self.update)}

    def BundleAdjustmentOptions(self):
        return SimpleNamespace(ceres=SimpleNamespace(solver_options=SimpleNamespace()))

    def bundle_adjustment(self, best, ba):
        assert not ba.ceres.use_gpu
        assert ba.ceres.solver_options.num_threads == 2

    def update(self):
        self.updated = True


IDS = {f"{i:04}.bmp": i for i in list(range(0, 240, 3)) + [239]}


def test_pivot_when_central_pair_does_not_resolve_depth(tmp_path):
    col = Stub([(81, 2000), (69, 4228), (81, 4027)])
    result = bundle(col, None, None, IDS, tmp_path, 2)
    assert col.updated and result.num_points3D() == 4027
    assert col.seeds == [(105, 138, False), (78, 111, False), (126, 159, False)]


def test_all_weak_pairs_still_fail_including_automatic(tmp_path):
    col = Stub([(0, 0), (78, 1978), (77, 4280), (78, 2000), (75, 7629)])
    with pytest.raises(ValueError, match="Too few"):
        bundle(col, None, None, IDS, tmp_path, 2)
    assert col.seeds[-1] == (-1, -1, True)
    assert not col.updated
