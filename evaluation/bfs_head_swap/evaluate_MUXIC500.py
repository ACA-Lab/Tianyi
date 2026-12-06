"""Evaluate BFS head swap on the 50 frozen Syn-Vis pairs on MetaX C500."""

from pathlib import Path

from evaluation.imgedit.evaluate_MUXIC500 import main

if __name__ == "__main__":
    main(
        models=("bfs_head_swap", "blitz_head_swap"),
        benchmark="synvis_faces",
        settings=Path(__file__).resolve().with_name("synvis.json"),
        judge_pythonpaths={
            "bfs_head_swap": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "blitz_head_swap": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
        },
    )
