# SPARK Chroma Preview

The archived ComfyUI workflow generated 1152 × 896 images on one A100 using 40 dpmpp_2m steps on the simple schedule and CFG 4. [Checkpoint](https://huggingface.co/SG161222/SPARK.Chroma_preview/tree/b23f3f761302b9b33ad6de7c1f5ae4d7fc3646f2) · [Workflow](workflow.json)

```sh
bash tianyi/models/spark_chroma_preview/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/spark_chroma_preview/bench.png
```

GenEval accepted 79/80 single-object images and 17/20 two-object images. Mean category accuracy was **0.91875**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model spark_chroma_preview
```
