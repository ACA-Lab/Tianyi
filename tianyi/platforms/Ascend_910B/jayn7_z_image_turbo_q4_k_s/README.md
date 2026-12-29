# Jayn7 Z-Image-Turbo Q4_K_S on Ascend 910B

The [Q4_K_S transformer](https://huggingface.co/jayn7/Z-Image-Turbo-GGUF) uses the text encoder and VAE from [Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo).

```sh
bash tianyi/platforms/Ascend_910B/jayn7_z_image_turbo_q4_k_s/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
python3 -m evaluation.geneval.evaluate_ascend910b --model jayn7_z_image_turbo_q4_k_s
```

On the first 100 [GenEval prompts](../../../../evaluation/geneval/), 910B and A100 both scored **0.95**.
