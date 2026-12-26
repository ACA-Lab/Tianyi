"""Render pixelSplat target views on MLU590."""

from tianyi.models.pixelsplat.infer import AUTHOR_INDEX, main, render


def render_mlu(dataset, output, index=AUTHOR_INDEX):
    render(
        dataset,
        output,
        index,
        module="tianyi.platforms.MLU_590.pixelsplat.runner",
    )


if __name__ == "__main__":
    main(render_mlu)
