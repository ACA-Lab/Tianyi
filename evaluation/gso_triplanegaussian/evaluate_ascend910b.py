"""Evaluate TriplaneGaussian on ten registered GSO objects with Ascend 910B."""

from evaluation.ascend910b import evaluate_directory

if __name__ == "__main__":
    evaluate_directory(
        "gso_triplanegaussian",
        "/opt/tianyi/triplanegaussian:/opt/tianyi/triplanegaussian/point-e:/opt/tianyi/one2345/deps:/opt/tianyi/wam",
        "-c",
        "from evaluation.gso_triplanegaussian.evaluate import main; "
        "from tianyi.platforms.Ascend_910B.triplanegaussian.infer import reconstruct; "
        "main(run=reconstruct)",
    )
