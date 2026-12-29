# Leejet Z-Image-Turbo Q3_K on Ascend 910B

The [Leejet Q3_K transformer](https://huggingface.co/leejet/Z-Image-Turbo-GGUF) uses [Qwen3-4B](https://huggingface.co/Comfy-Org/Z-Image) and the [Z-Image-Turbo VAE](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo). The [workflow](../../../models/leejet_z_image_turbo_q3_k/workflow.json) runs 50 Euler steps at 512 × 512 with CFG 7.5.

```sh
bash tianyi/platforms/Ascend_910B/leejet_z_image_turbo_q3_k/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
python3 -m evaluation.geneval.evaluate_ascend910b --model leejet_z_image_turbo_q3_k
```

On the first 100 [GenEval prompts](../../../../evaluation/geneval/), 910B and A100 both scored **0.74375**.
