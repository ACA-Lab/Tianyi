"""Score the 50 Syn-Vis portrait pairs on MetaX C500."""

from evaluation.imgedit.evaluate_MUXIC500 import main

if __name__ == "__main__":
    main(
        models=("klein_9b_synvis_face_swap",),
        benchmark="synvis_faces",
        settings="synvis.json",
        judge_device_map="auto",
        judge_pythonpaths={
            "klein_9b_synvis_face_swap": "/opt/tianyi/imgedit-judge:/opt/tianyi/tokenizers-0.21.2:/opt/tianyi/transformers-4.51",
        },
    )
