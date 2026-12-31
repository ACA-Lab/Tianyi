# SPARK Chroma Preview on Ascend 910B

The [workflow](../../../models/spark_chroma_preview/workflow.json) uses the [SPARK weights, T5 encoder and VAE](https://huggingface.co/SG161222/SPARK.Chroma_preview) to generate 1152 × 896 images in 40 DPM++ 2M steps at CFG 4.

```bash
bash tianyi/platforms/Ascend_910B/spark_chroma_preview/run.sh \
    --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

Mean category accuracy on the first 100 [GenEval prompts](../../../../evaluation/geneval/) was 0.925.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model spark_chroma_preview
```
