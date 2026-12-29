# Fantasy Card Diffusion on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/volrath50/fantasy-card-diffusion/tree/a55f183e9ac8dfefb6b98b4ea4d0c5e2ca04ed17) and [A100 settings](../../../models/fantasy_card_diffusion/config.json).

```bash
bash tianyi/platforms/Ascend_910B/fantasy_card_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The first 100 [GenEval prompts](../../../../evaluation/geneval/) scored **0.73125**.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model fantasy_card_diffusion
```
