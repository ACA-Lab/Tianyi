from tianyi.models.ltx23_chinese_drama_canny.infer import parse_request
from tianyi.platforms.Ascend_910B.comfy_ltx import main


def link_guides(directory, graph, request):
    folder = graph["24"]["inputs"]["folder"]
    (directory / folder).symlink_to(request["guides"].resolve())


if __name__ == "__main__":
    main(
        "ltx23_chinese_drama_canny",
        requests=[parse_request()],
        prepare_input=link_guides,
        native_noise=True,
    )
