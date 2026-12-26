# Vintedois Diffusion v0.1 on MLU590

[Vintedois Diffusion v0.1](https://huggingface.co/22h/vintedois-diffusion-v0-1/tree/69a0886380052da9cbae1573c864d91752725dc9)
is a Stable Diffusion fine-tune trained on short captions. Add
`estilovintedois` at the start of a prompt to emphasize its style.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the weights from Hugging Face and loads them in FP16.
The [A100 configuration](../../../models/vintedois_diffusion_v0_1/config.json) sets
512 × 512 output, 50 PNDM steps and guidance 7.5. A CPU generator supplies
the initial noise.

```bash
bash tianyi/platforms/MLU_590/vintedois_diffusion_v0_1/run.sh \
    --prompt 'estilovintedois, a mountain village at dawn' \
    --seed 42 --output /outputs/village.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model vintedois_diffusion_v0_1
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged with seeds 42–141. The score averages the accuracy on 80 single-object
prompts and 20 two-object prompts, with equal weight for each group.
