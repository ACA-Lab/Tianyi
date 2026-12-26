"""Render MVSplat's DTU preset on MLU590."""

from tianyi.models.mvsplat.infer import main, render


def render_mlu(dataset, output, index=None):
    return render(
        dataset, output, index, module="tianyi.platforms.MLU_590.mvsplat.runner"
    )


if __name__ == "__main__":
    main(render_mlu)
