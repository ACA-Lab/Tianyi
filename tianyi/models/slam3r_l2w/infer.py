"""Register two SLAM3R point maps in the reference view using Local-to-World."""

from pathlib import Path

import torch
from slam3r.models import Image2PointsModel, Local2WorldModel

from tianyi.models.slam3r_i2p.infer import (
    load_model,
    load_views,
    point_map,
    run,
    to_arrays,
)


@torch.inference_mode()
def infer_scene(paths):
    views = load_views(paths)
    i2p_config = Path(__file__).parents[1] / "slam3r_i2p" / "config.json"
    i2p = load_model(Image2PointsModel, i2p_config)
    reference, camera = i2p(views, ref_id=0)
    views[0]["pts3d_world"] = point_map(reference)
    views[1]["pts3d_cam"] = point_map(camera)
    _, tokens, positions = i2p._encode_multiview(views, normalize=False)
    for view, token, position in zip(views, tokens, positions):
        view["img_tokens"], view["img_pos"] = token, position

    del i2p
    torch.cuda.empty_cache()
    l2w = load_model(Local2WorldModel, Path(__file__).with_name("config.json"))
    return to_arrays(l2w(views, ref_ids=0))


if __name__ == "__main__":
    run(infer_scene, __doc__)
