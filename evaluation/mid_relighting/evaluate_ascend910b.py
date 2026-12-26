"""Run the 50 frozen Multi-Illumination relighting requests and ImgEdit Judge."""

from evaluation.imgedit.evaluate import main

if __name__ == "__main__":
    main(ascend=True, benchmark="mid_relighting")
