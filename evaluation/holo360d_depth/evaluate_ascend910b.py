"""Score DreamCube radial depth on the five unseen faces of each Holo360D panorama."""

from evaluation.ascend910b import evaluate_directory

if __name__ == "__main__":
    evaluate_directory(
        "holo360d_depth_ascend910b",
        "/opt/tianyi/dreamcube:/opt/sd1",
        "-m",
        "evaluation.holo360d_depth._score_ascend910b",
        "--model",
        "dreamcube",
    )
