# Unsloth Qwen-Image-2512 Q4_K_M on Ascend 910B

The runner downloads the [Q4_K_M checkpoint](https://huggingface.co/unsloth/Qwen-Image-2512-GGUF), text encoder and VAE from Hugging Face.

```bash
bash tianyi/platforms/Ascend_910B/unsloth_qwen_image_2512_q4_k_m/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Generate and score the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model unsloth_qwen_image_2512_q4_k_m
```
