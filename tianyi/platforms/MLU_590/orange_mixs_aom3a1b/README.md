# OrangeMixs AOM3A1B on MLU590

[AOM3A1B](https://huggingface.co/WarriorMama777/OrangeMixs/tree/ec9df50045e9687fd7ea8116db84c4ad5c4a4358/Models/AbyssOrangeMix3) is a Stable Diffusion checkpoint for illustrations. The [A100 workflow](../../../models/orange_mixs_aom3a1b/workflow.json) uses CLIP skip 2, 28 DPM++ 2M steps with the Karras schedule, guidance 8 and a fixed negative prompt.

## Inference

Run from the repository root. The launcher downloads the checkpoint from Hugging Face. For a new cache, run `python3 -m scripts.build_mlu590_sincos` once on an A100 with the same `HF_HOME`. The MLU uses the shared frequencies to compute each timestep embedding.

```sh
bash tianyi/platforms/MLU_590/orange_mixs_aom3a1b/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model orange_mixs_aom3a1b
```

[GenEval](../../../../evaluation/geneval/README.md) generates one 512 × 512 image per prompt with seeds 42–141. The score gives equal weight to the 80 single-object prompts and the 20 two-object prompts.
