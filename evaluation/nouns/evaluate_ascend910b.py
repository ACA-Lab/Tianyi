"""Extract Nouns features on Ascend 910B and compute FID and KID on CPU."""

from evaluation.nouns.evaluate import ROOT, main


def score(config):
    return [
        "bash",
        ROOT / "scripts/run_ascend910b.sh",
        "-m",
        "evaluation.nouns._score",
        str(config["feature_raster"]),
        "--device",
        "npu:0",
        "--kid-device",
        "cpu",
        "--batch-size",
        str(config.get("score_batch_size", 64)),
    ]


if __name__ == "__main__":
    main("platforms/Ascend_910B", "nouns-ascend910b", score)
