"""Register two views with SLAM3R Local-to-World on MLU590."""

from pathlib import Path

import torch
import torch_mlu  # noqa: F401
from slam3r.models import Image2PointsModel, Local2WorldModel

from tianyi.models.slam3r_i2p.infer import (
    load_model,
    load_views,
    point_map,
    run,
    to_arrays,
)

MODELS = Path(__file__).resolve().parents[3] / "models"


@torch.inference_mode()
def infer_scene(paths):
    torch.backends.mlu.matmul.allow_tf32 = True
    torch.set_num_threads(4)
    device = "mlu:0"
    views = load_views(paths, device)
    i2p = load_model(Image2PointsModel, MODELS / "slam3r_i2p/config.json", device)
    reference, camera = i2p(views, ref_id=0)
    views[0]["pts3d_world"] = point_map(reference)
    views[1]["pts3d_cam"] = point_map(camera)
    _, tokens, positions = i2p._encode_multiview(views, normalize=False)
    for view, token, position in zip(views, tokens, positions):
        view["img_tokens"], view["img_pos"] = token, position

    del i2p
    torch.mlu.empty_cache()
    l2w = load_model(Local2WorldModel, MODELS / "slam3r_l2w/config.json", device)
    return to_arrays(l2w(views, ref_ids=0))


if __name__ == "__main__":
    run(infer_scene, __doc__)
