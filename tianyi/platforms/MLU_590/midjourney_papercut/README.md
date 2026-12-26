# MidJourney PaperCut on MLU590

[MidJourney PaperCut](https://huggingface.co/ShadoWxShinigamI/MidJourney-PaperCut/tree/1cd36e9ffccedf8be2746e2f41d8fc7531280a7d)
generates scenes that look like layers of cut paper. Start the prompt
with the author’s trigger word `mdjrny-pprct` to bring out the layered edges.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the weights from Hugging Face and loads them in FP16.
The [A100 configuration](../../../models/midjourney_papercut/config.json) sets
512 × 512 output, 50 PNDM steps and guidance 7.5. A CPU generator supplies
the initial noise.

```bash
bash tianyi/platforms/MLU_590/midjourney_papercut/run.sh \
    --prompt 'mdjrny-pprct a red fox in a snowy forest' \
    --seed 42 --output /outputs/fox.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model midjourney_papercut
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged with seeds 42–141. The CPU detector scores 80 single-object and
20 two-object prompts. Each group contributes half of the final score.
