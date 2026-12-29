# Z-Image Q4_K_S on Ascend 910B

The [Q4_K_S model](https://huggingface.co/jayn7/Z-Image-GGUF) uses [Qwen3-4B and the Z-Image VAE](https://huggingface.co/Comfy-Org/Z-Image). The [workflow](../../../models/jayn7_z_image_q4_k_s/workflow.json) runs 25 steps at 1024 × 1024 with CFG 4.

```sh
bash tianyi/platforms/Ascend_910B/jayn7_z_image_q4_k_s/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
python3 -m evaluation.geneval.evaluate_ascend910b --model jayn7_z_image_q4_k_s
```

On the first 100 [GenEval prompts](../../../../evaluation/geneval/), 910B and A100 both scored **0.925**.
