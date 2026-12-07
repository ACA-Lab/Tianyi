"""Evaluate 53 MetaX C500 portraits against public government photographs."""

from evaluation.obama_portraits.evaluate import ROOT, evaluate

if __name__ == "__main__":
    evaluate(
        ROOT / "tianyi/platforms/MUXI_C500/obama_ddpm/run.sh",
        [ROOT / "scripts/run_muxic500.sh", "--cpu"],
        "outputs/obama_ddpm_muxic500",
        scorer_env={
            "TIANYI_MUXI_PYTHONPATH": (
                "/opt/tianyi/clean-fid:/opt/tianyi/wam:"
                "/opt/tianyi/vbench-runtime/lib/python3.10/site-packages"
            ),
        },
    )
