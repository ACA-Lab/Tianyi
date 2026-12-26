# Krea 2 Turbo Q4_K_M on MLU590

This ComfyUI workflow uses the Krea 2 Turbo Q4_K_M denoiser, the scaled FP8 Qwen3-VL text encoder and the Qwen-Image VAE. It runs on one MLU590 and generates 1280 × 720 images with eight ER-SDE steps, CFG 1 and the simple schedule. [Checkpoint](https://huggingface.co/vantagewithai/Krea-2-Turbo-GGUF/tree/390847e2835c16bdf82303731e3d35b874760d89) · [Workflow](../../../models/krea2_turbo_q4_k_m/workflow.json)

```sh
bash tianyi/platforms/MLU_590/krea2_turbo_q4_k_m/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/krea2_turbo_q4_k_m/bench.png
```

On the shared 100-prompt GenEval set, MLU590 scored **0.96250** and A100 scored **0.96875**. The command generates images on MLU590 and scores them on CPU.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model krea2_turbo_q4_k_m
```
