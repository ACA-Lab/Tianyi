# SPARK Chroma V1

The archived ComfyUI workflow generated 1152 × 896 images on one A100 using 40 dpmpp_2m steps on the simple schedule and CFG 4. [Checkpoint](https://huggingface.co/SG161222/SPARK.Chroma_v1/tree/61c8d52847117642cb6bc25a7059b0aebd807b94) · [Workflow](workflow.json)

```sh
bash tianyi/models/spark_chroma_v1/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/spark_chroma_v1/bench.png
```

GenEval accepted 75/80 single-object images and 16/20 two-object images. Mean category accuracy was **0.86875**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model spark_chroma_v1
```
