# Unsloth Qwen-Image-2512 Q4_K_M

Generate 1664 × 928 images with the publisher’s Q4_K_M GGUF denoiser. The A100 workflow used the scaled FP8 Qwen 2.5 VL 7B text encoder, the Qwen-Image VAE, Euler with the simple schedule, shift 3.1, 50 steps and CFG 4. The negative prompt is stored in the workflow. [Checkpoint](https://huggingface.co/unsloth/Qwen-Image-2512-GGUF/tree/1626d7531f84b4d2ea1cd6d2e69f41ec027dd354) · [Workflow](workflow.json)

```sh
bash tianyi/models/unsloth_qwen_image_2512_q4_k_m/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/unsloth_qwen_image_2512_q4_k_m/bench.png
```

GenEval accepted 80/80 single-object images and 18/20 two-object images. Mean category accuracy was **0.95**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model unsloth_qwen_image_2512_q4_k_m
```
