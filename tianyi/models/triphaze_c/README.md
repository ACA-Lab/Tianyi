# TriPhaze C

The archived A100 run used the merged SD 1.5 checkpoint at 512 × 512, with 50 DDIM steps, CFG 7.5, and an FP16 VAE. [Checkpoint](https://huggingface.co/Lucetepolis/TriPhaze/tree/668dea173c3531b3cb73c1d0f0ddce819b80edfa)

```bash
bash tianyi/models/triphaze_c/run.sh --prompt 'a photo of a bench' --output /outputs/triphaze_c.png
python3 evaluation/geneval/evaluate.py --model triphaze_c
```

The archived GenEval100 score is **0.73125**, the macro mean of the single-object and two-object categories in the first 100 prompts.
