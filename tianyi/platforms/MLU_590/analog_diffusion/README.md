# Analog Diffusion on MLU590

[Analog Diffusion](https://huggingface.co/wavymulder/Analog-Diffusion/tree/211449c273875dedc683fdb5a95d8a0ff9d76484)
is a Stable Diffusion 1.5 fine-tune for film photography.
Use `analog style` in the prompt to request the effect.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the weights from Hugging Face and loads them in FP16.
The [A100 configuration](../../../models/analog_diffusion/config.json) sets
512 × 512 output, 50 PNDM steps and guidance 7.5. A CPU generator supplies
the initial noise.

```bash
bash tianyi/platforms/MLU_590/analog_diffusion/run.sh \
    --prompt 'analog style, a red bicycle on a cobbled street, late afternoon' \
    --seed 42 --output /outputs/bicycle.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model analog_diffusion
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged with seeds 42–141. The CPU detector scores 80 single-object and
20 two-object prompts. Each group contributes half of the final score.
