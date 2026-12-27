import numpy as np

from tianyi.models.ltx23_mergegreen.frames import FRAME_COUNT
from tianyi.models.ltx23_mergegreen.infer import parse_requests, prepare_guide
from tianyi.platforms.Ascend_910B.comfy_ltx import main


def write_guide(directory, graph, request):
    canvas = graph["8"]["inputs"]
    size = canvas["height"], canvas["width"]
    frames = request.get("frames", list(range(FRAME_COUNT)))
    guide = prepare_guide(request["video"], frames, size)
    np.save(directory / graph["24"]["inputs"]["file"], guide)


if __name__ == "__main__":
    main("ltx23_mergegreen", requests=parse_requests(), prepare_input=write_guide)
