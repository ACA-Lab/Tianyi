# QuantStack Qwen-Image Q6_K on Ascend 910B

The [50-step Euler workflow](../../../models/quantstack_qwen_image_q6_k/workflow.json) downloads the [Q6_K denoiser](https://huggingface.co/QuantStack/Qwen-Image-GGUF), [text encoder and VAE](https://huggingface.co/Comfy-Org/Qwen-Image) on first use.

```bash
bash tianyi/platforms/Ascend_910B/quantstack_qwen_image_q6_k/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Both 910B and A100 scored 0.99375 on the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model quantstack_qwen_image_q6_k
```
