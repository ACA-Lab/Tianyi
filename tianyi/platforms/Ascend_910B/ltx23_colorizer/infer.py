import shutil

from tianyi.models.ltx23_colorizer.infer import parse_requests
from tianyi.platforms.Ascend_910B.comfy_ltx import main


def first_frame(directory, graph, request):
    frame = directory / "first-frame.png"
    shutil.copyfile(request["first_frame"], frame)
    graph["2004"]["inputs"]["image"] = frame.name
    if "prompt" in request:
        graph["2483"]["inputs"]["text"] = request["prompt"]


if __name__ == "__main__":
    main(
        "ltx23_colorizer",
        requests=parse_requests(),
        prepare_input=first_frame,
        video_node="5102",
        prompt_node="2483",
        seed_nodes=("4832",),
        save_node="4852",
        native_noise=True,
    )
