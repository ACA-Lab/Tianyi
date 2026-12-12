# Fantasy Card Diffusion on MLU590

[Fantasy Card Diffusion](https://huggingface.co/volrath50/fantasy-card-diffusion/tree/a55f183e9ac8dfefb6b98b4ea4d0c5e2ca04ed17)
is a Stable Diffusion fine-tune for fantasy illustrations. In the prompt,
use `MTG card art` and describe the setting and subject.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the weights from Hugging Face and loads them in FP16.
The [A100 configuration](../../../models/fantasy_card_diffusion/config.json) sets
512 × 512 output, 50 PNDM steps and guidance 7.5. A CPU generator supplies
the initial noise.

```bash
bash tianyi/platforms/MLU_590/fantasy_card_diffusion/run.sh \
    --prompt 'MTG card art, a stone observatory above a foggy valley, twilight' \
    --seed 42 --output /outputs/observatory.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model fantasy_card_diffusion
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged with seeds 42–141. The CPU detector scores 80 single-object and
20 two-object prompts. Each group contributes half of the final score.
