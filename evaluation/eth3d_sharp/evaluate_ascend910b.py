"""Run SHARP and full-frame DISTS/LPIPS on Ascend and rasterize on CPU."""

from functools import partial

from evaluation.eth3d_sharp.evaluate import main, render_pairs
from tianyi.platforms.Ascend_910B.apple_sharp.infer import configure, predict
from tianyi.platforms.Ascend_910B.apple_sharp.rasterizer import render


def render_view(scene, pose, intrinsics, *, image_width, image_height):
    return render(
        scene, pose[0], intrinsics[0], (image_width, image_height), "linearRGB"
    )


if __name__ == "__main__":
    render_on_cpu = partial(
        render_pairs, predict_image=predict, renderer=render_view, render_device="cpu"
    )
    main(device=configure(), render=render_on_cpu)
