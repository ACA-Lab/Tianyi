# Counterfeit v2.0 on MLU590

[Counterfeit v2.0](https://huggingface.co/gsdf/Counterfeit-V2.0/tree/8bcd697e7e6e5f5455fe647b74752c4df8b286be)
is an anime illustration model. The benchmark uses the published Diffusers
components and generates one image per prompt in a single pass.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the weights from Hugging Face and loads them in FP16.
The [A100 configuration](../../../models/counterfeit_v2_0/config.json) sets
512 × 512 output, 50 PNDM steps and guidance 7.5. A CPU generator supplies
the initial noise.

```bash
bash tianyi/platforms/MLU_590/counterfeit_v2_0/run.sh \
    --prompt 'a coastal village seen from a hill, clear sky, anime illustration' \
    --seed 42 --output /outputs/coast.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model counterfeit_v2_0
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged with seeds 42–141. The CPU detector scores 80 single-object and
20 two-object prompts. Each group contributes half of the final score.
