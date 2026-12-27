"""Evaluate the four-step PiD FLUX decoder on Ascend 910B."""

from evaluation.ascend910b import evaluate

if __name__ == "__main__":
    evaluate(
        "div2k_pid",
        ["pid_flux_2k"],
        "div2k",
        python_paths={"pid_flux_2k": "/opt/tianyi/pid"},
    )
