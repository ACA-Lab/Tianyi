# Würstchen Prior on MLU590

Würstchen generates an image in two stages. The prior maps the text prompt
to a compact image representation. The decoder turns it into a 512 × 512 image.
Both stages run in FP16 on the same MLU590.

## Inference

Run from the repository root. The first run downloads the
[prior](https://huggingface.co/warp-ai/wuerstchen-prior/tree/c41be6339e1b93f95ece99825327cdf9f4abc436)
and [decoder](https://huggingface.co/warp-ai/wuerstchen/tree/c3da41406ddd4d9c48c49aa93981a82354351b83)
from Hugging Face. The [A100 settings](../../../models/wuerstchen_prior/config.json)
use 50 prior steps at guidance 7.5 and 12 decoder steps at guidance 0.
Both stages draw from the same seeded CPU generator.

```bash
bash tianyi/platforms/MLU_590/wuerstchen_prior/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/wuerstchen_prior/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model wuerstchen_prior
```

[GenEval](../../../../evaluation/geneval/README.md) generates 100 images with seeds
42–141. The CPU evaluator counted 76/80 single-object and 5/20 two-object
matches for MLU590. Mean accuracy was **0.60000** on MLU590 and **0.63125** on A100.
