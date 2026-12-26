# Artstation Diffusion on MLU590

[Artstation Diffusion](https://huggingface.co/hakurei/artstation-diffusion/tree/0686c531f78cd67793ce766bcca4e9f13e798309)
is a Stable Diffusion fine-tune for concept art. Describe a subject,
its surroundings and the lighting in the prompt.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the weights from Hugging Face and loads them in FP16.
The [A100 configuration](../../../models/artstation_diffusion/config.json) sets
512 × 512 output, 50 PNDM steps and guidance 7.5. A CPU generator supplies
the initial noise.

```bash
bash tianyi/platforms/MLU_590/artstation_diffusion/run.sh \
    --prompt 'an old stone bridge over a quiet river, morning fog, concept art' \
    --seed 42 --output /outputs/bridge.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model artstation_diffusion
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged with seeds 42–141. The CPU detector scores 80 single-object and
20 two-object prompts. Each group contributes half of the final score.
