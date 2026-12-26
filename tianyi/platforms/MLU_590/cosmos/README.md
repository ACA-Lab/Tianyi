# Cosmos on MLU590

[Cosmos](https://huggingface.co/carlosabadia/cosmos/tree/e711d7912a527aef2a41c1daebdd5e28efe41caf)
is a DreamBooth checkpoint trained on space imagery. Use the author’s
phrase `cms cosmos` to describe a celestial scene.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the weights from Hugging Face and loads them in FP16.
The [A100 configuration](../../../models/cosmos/config.json) sets
512 × 512 output, 50 PNDM steps and guidance 7.5. A CPU generator supplies
the initial noise.

```bash
bash tianyi/platforms/MLU_590/cosmos/run.sh \
    --prompt 'cms cosmos, a spiral galaxy above an icy landscape' \
    --seed 42 --output /outputs/galaxy.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model cosmos
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged with seeds 42–141. The CPU detector scores 80 single-object and
20 two-object prompts. Each group contributes half of the final score.
