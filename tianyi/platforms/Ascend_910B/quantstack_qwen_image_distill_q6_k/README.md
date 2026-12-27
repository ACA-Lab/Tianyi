# QuantStack Qwen-Image-Distill Q6_K on Ascend 910B

The [15-step workflow](../../../models/quantstack_qwen_image_distill_q6_k/workflow.json) uses the [Q6_K denoiser](https://huggingface.co/QuantStack/Qwen-Image-Distill-GGUF) and [Qwen text encoder and VAE](https://huggingface.co/Comfy-Org/Qwen-Image). The first run downloads all three files.

```bash
tianyi/platforms/Ascend_910B/quantstack_qwen_image_distill_q6_k/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model quantstack_qwen_image_distill_q6_k
```
