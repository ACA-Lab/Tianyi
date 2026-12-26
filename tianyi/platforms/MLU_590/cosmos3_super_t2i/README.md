# Cosmos3 Super Text2Image on MLU590

[NVIDIA Cosmos3 Super](https://huggingface.co/nvidia/Cosmos3-Super-Text2Image/tree/6d029507a7b5e0c35642aa48d24d043e379c6bcd) generates a 1024 × 1024 image from a text prompt. It runs in BF16 on one MLU590. The first 28 transformer blocks stay on the card while the remaining blocks stream from host memory. MLU attention scales the query–key product once per group. UniPC rounds its device coefficients to BF16 before scaling the latents.

## Inference

Use the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images). The first run downloads the model and its safety checker from Hugging Face. Run `python3 -m scripts.build_mlu590_sincos` once on an A100 and share `$HF_HOME/tianyi/a100-sincos` with the MLU host to reproduce the initial noise.

```bash
MLU_CARD=0 bash tianyi/platforms/MLU_590/cosmos3_super_t2i/run.sh \
    --prompt "A ceramic vase on a wooden table" --seed 42 --output /outputs/cosmos3.png
```

The UniPC sampler uses 50 steps, guidance 4 and flow shift 3. The image is saved to `outputs/cosmos3.png`.

## Evaluation

```bash
python3 evaluation/cosmos3_geneval/evaluate_MLU590.py --model cosmos3_super_t2i
```

The script generates one image for each of the first 100 [GenEval](https://github.com/djghosh13/geneval) prompts with seeds 42–141. At seed 115, the A100 benchmark retried the knife prompt after a text refusal. Evaluation follows that procedure for this prompt only and checks the generated image before saving it. Inference keeps both checks.

The shared image runs the GenEval detector on CPU. Use `--score-only` to score images already in `outputs/cosmos3_super_t2i/geneval100`.
