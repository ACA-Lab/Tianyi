# SPARK Chroma Preview on MetaX C500

SPARK Chroma Preview is a text-to-image model. The shared C500 Docker image
runs the same ComfyUI workflow as A100 and downloads the
[SPARK checkpoint, FP16 T5 encoder and VAE](https://huggingface.co/SG161222/SPARK.Chroma_preview/tree/b23f3f761302b9b33ad6de7c1f5ae4d7fc3646f2)
from Hugging Face. The workflow produces 1152 × 896 images with 40
DPM++ 2M steps, the simple schedule and CFG 4.

```sh
bash tianyi/platforms/MUXI_C500/spark_chroma_preview/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/spark-bench.png
```

Run the [GenEval evaluation](../../../../evaluation/geneval/README.md) with
the same shared C500 image. The frozen 100 prompts scored **0.925** on C500
and **0.91875** on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model spark_chroma_preview
```
