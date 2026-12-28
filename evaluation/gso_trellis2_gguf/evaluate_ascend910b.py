"""Score the TRELLIS.2 GGUF Q4 mesh on the registered GSO view."""

from evaluation.ascend910b import evaluate_directory

if __name__ == "__main__":
    evaluate_directory(
        "gso_trellis2_gguf",
        "",
        "-c",
        "from evaluation.gso_trellis2_gguf.evaluate import main; "
        "from tianyi.platforms.Ascend_910B.trellis2_gguf_q4.infer import reconstruct; "
        "main(reconstruct)",
    )
