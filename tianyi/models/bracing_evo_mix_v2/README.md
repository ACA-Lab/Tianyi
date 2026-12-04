# BracingEvoMix v2

The archived A100 run used the merged SD 1.5 checkpoint at 512 × 512, with 50 DDIM steps, CFG 7.5, and an FP32 VAE. [Checkpoint](https://huggingface.co/sazyou-roukaku/BracingEvoMix/tree/fc6b0c84c209824bcf961185ec3f4b9c1c591699)

```bash
bash tianyi/models/bracing_evo_mix_v2/run.sh --prompt 'a photo of a bench' --output /outputs/bracing_evo_mix_v2.png
python3 evaluation/geneval/evaluate.py --model bracing_evo_mix_v2
```

The archived GenEval100 score is **0.81875**, the macro mean of the single-object and two-object categories in the first 100 prompts.
