# SPARK.Chroma v1 on MLU590

[SPARK.Chroma v1](https://huggingface.co/SG161222/SPARK.Chroma_v1) is a text-to-image checkpoint for ComfyUI. The [shared workflow](../../../models/spark_chroma_v1/workflow.json) generates 1152 × 896 images with DPM++ 2M, the simple schedule, 40 steps and CFG 4. The MLU runner matches PyTorch 2.6 rounding in Chroma’s BF16 normalization layers.

## Inference

Use the [MLU590 image](../../../../dockerfiles/Dockerfile_MLU590) and point `HF_HOME` at the shared Hugging Face cache. If the cache is empty, run `python3 -m scripts.build_mlu590_sincos` once on an A100 to prepare the modulation frequencies. The first inference downloads the checkpoint, T5 encoder and VAE from Hugging Face.

```bash
bash tianyi/platforms/MLU_590/spark_chroma_v1/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/spark_chroma_v1/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model spark_chroma_v1
```

GenEval generates 100 images on MLU590 with seeds 42–141 and scores them on CPU. The mean of the single-object and two-object accuracies is 0.85.
