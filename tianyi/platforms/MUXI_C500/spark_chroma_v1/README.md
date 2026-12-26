# SPARK Chroma V1 on MetaX C500

[SPARK Chroma V1](https://huggingface.co/SG161222/SPARK.Chroma_v1)
is a text-to-image model for realistic scenes. It runs the [A100 ComfyUI
workflow](../../../models/spark_chroma_v1/workflow.json) on C500.

## Inference

Use the [shared C500 image](../whitebox_cartoonizer/README.md#inference)
and set `MUXI_RENDER_DEVICE` to the allocated render node. Run from the
repository root. The launcher downloads the
[V1 checkpoint](https://huggingface.co/SG161222/SPARK.Chroma_v1/tree/61c8d52847117642cb6bc25a7059b0aebd807b94)
and the [T5 encoder and VAE](https://huggingface.co/SG161222/SPARK.Chroma_preview/tree/b23f3f761302b9b33ad6de7c1f5ae4d7fc3646f2)
from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/spark_chroma_v1/run.sh \
  --prompt 'a lighthouse overlooking a rocky coast at dusk' --seed 42 \
  --output /outputs/spark_chroma_v1/lighthouse.png
```

The workflow generates a 1152 × 896 image with 40 DPM++ 2M steps,
the simple schedule, CFG 4 and the [author's negative prompt](https://huggingface.co/SG161222/SPARK.Chroma_v1#optimal-generation-settings).

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses all 553 prompts
and CPU seeds 42–594.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model spark_chroma_v1 --full
```

Images and scores go to `outputs/spark_chroma_v1/geneval553_muxic500/`.
Add `--score-only` to score an existing run.
