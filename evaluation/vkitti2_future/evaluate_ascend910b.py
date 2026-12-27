from evaluation.vkitti2_future.evaluate import ROOT, main

if __name__ == "__main__":
    main(
        inference=ROOT / "tianyi/platforms/Ascend_910B/vista/run.sh",
        score_command=(ROOT / "scripts/run_ascend910b.sh",),
        output_dir=ROOT / "outputs/vista/vkitti2-ascend910b",
    )
