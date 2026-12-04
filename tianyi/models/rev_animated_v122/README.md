# ReV Animated v1.2.2

The archived A100 run used the merged SD 1.5 checkpoint at 512 × 512, with 50 DDIM steps, CFG 7.5, and the checkpoint’s FP16 VAE. [Checkpoint](https://huggingface.co/s6yx/ReV_Animated/tree/e77d9937e1d3772579eb9f94f415f2a69b517e49)

```bash
bash tianyi/models/rev_animated_v122/run.sh --prompt 'a photo of a bench' --output /outputs/rev_animated_v122.png
python3 evaluation/geneval/evaluate.py --model rev_animated_v122
```

The archived GenEval100 score is **0.825**, the macro mean of the single-object and two-object categories in the first 100 prompts.
