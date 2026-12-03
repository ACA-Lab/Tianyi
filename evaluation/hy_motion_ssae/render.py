"""Render the author's wooden mesh at the 16 native frames used by SSAE."""

import json
import os
import re
import subprocess
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

import numpy as np


def viewer(template, motion):
    with np.load(motion, allow_pickle=False) as data:
        poses = data["poses"]
        rotations = poses.reshape(len(poses), -1)
        roots = data["Rh"]
        translations = data["trans"]
        gender = str(data["gender"][0])
        shapes = data["betas"].tolist()
        frames = [
            [
                {
                    "id": 0,
                    "gender": gender,
                    "Rh": roots[i : i + 1].tolist(),
                    "Th": translations[i : i + 1].tolist(),
                    "poses": rotations[i : i + 1].tolist(),
                    "shapes": shapes,
                }
            ]
            for i in range(len(rotations))
        ]
    html = template.replace("{{ smpl_data_json }}", json.dumps(frames)).replace(
        "{{ caption_html }}", ""
    )
    html = html.replace(
        "https://raw.githubusercontent.com/chingswy/WoodenModel/refs/heads/main/dump_wooden",
        "/wooden",
    )
    html = html.replace("https://cdn.jsdelivr.net/npm/three@0.160.0/", "/three/")
    html = re.sub(
        r'\s*<script src="https://[^"]+"></script>|\s*<link[^>]+https://[^>]*>',
        "",
        html,
    )
    html = html.replace("requestAnimationFrame(animate);", "")
    point = html.rindex("</script>")
    controls = """window.setMotionFrame = i => {
        pauseAnimation(); currentFrame = i; updateFrame(); animate();
    };"""
    return html[:point] + controls + html[point:]


def render(rows, output):
    assets = Path(os.environ["HY_MOTION_ROOT"]) / "scripts/gradio"
    template = (assets / "templates/index_wooden_static.html").read_text()
    dest = output / "videos"
    dest.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="hy-render-") as directory:
        site = Path(directory)
        (site / "wooden").symlink_to(
            assets / "static/assets/dump_wooden", target_is_directory=True
        )
        (site / "three").symlink_to(
            Path(os.environ["NODE_PATH"]) / "three", target_is_directory=True
        )
        for row in rows:
            idx = row["idx"]
            (site / f"{idx}.html").write_text(
                viewer(template, output / "motions" / f"{idx}_000.npz")
            )
        handler = partial(SimpleHTTPRequestHandler, directory=site)
        with ThreadingHTTPServer(("127.0.0.1", 0), handler) as http:
            thread = Thread(target=http.serve_forever, daemon=True)
            thread.start()
            try:
                subprocess.run(
                    [
                        "node",
                        Path(__file__).with_name("render.cjs"),
                        f"http://127.0.0.1:{http.server_port}",
                        str(output / "examples.json"),
                        str(dest),
                    ],
                    check=True,
                )
            finally:
                http.shutdown()
                thread.join()
