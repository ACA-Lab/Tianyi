# Ranma Diffusion on MLU590

[Ranma Diffusion](https://huggingface.co/tashachan28/ranma_diffusion/tree/ac05508a09239607526a61ffcbe5c9482ffff635)
is a fine-tune of Anything V3 for illustrations in the style of late 1980s
anime. The author uses `80sanimestyle` in prompts to bring out that look.

## Inference

Run from the repository root with the [MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The runner downloads the checkpoint from Hugging Face and loads the text
encoder, U-Net and VAE in FP16. The [A100 settings](../../../models/ranma_diffusion/config.json)
produce a 512 × 512 image in 50 PNDM steps at guidance 7.5.

```bash
tianyi/platforms/MLU_590/ranma_diffusion/run.sh \
    --prompt '80sanimestyle, a seaside railway station at dusk' \
    --seed 42 --output /outputs/station.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one image per
prompt with CPU seeds 42–141. The 100 prompts are used as published.
The CPU detector scores 80 single-object and 20 two-object prompts.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model ranma_diffusion
```
