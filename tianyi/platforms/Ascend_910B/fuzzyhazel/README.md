# FuzzyHazel on Ascend 910B

The [workflow](../../../models/fuzzyhazel/workflow.json) downloads [FuzzyHazel](https://huggingface.co/Lucetepolis/FuzzyHazel) and [EasyNegative](https://huggingface.co/datasets/gsdf/EasyNegative). It samples at 768 × 512, then refines the upscaled latent at 1152 × 768.

```bash
bash tianyi/platforms/Ascend_910B/fuzzyhazel/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/fuzzyhazel/bench.png
```

Generate and score the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model fuzzyhazel
```
