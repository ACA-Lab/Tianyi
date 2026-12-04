# SEmix V3 A

The archived A100 run used the merged SD 1.5 checkpoint at 512 × 512, with 50 DDIM steps, CFG 7.5, and an FP32 VAE. [Checkpoint](https://huggingface.co/Deyo/SEmix/tree/a6d6d9288f88c84b82ee41815419e9ab60154ccc)

```bash
bash tianyi/models/semix_v3_a/run.sh --prompt 'a photo of a bench' --output /outputs/semix_v3_a.png
python3 evaluation/geneval/evaluate.py --model semix_v3_a
```

The archived GenEval100 score is **0.69375**, the macro mean of the single-object and two-object categories in the first 100 prompts.
