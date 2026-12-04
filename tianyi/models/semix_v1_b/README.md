# SEmix V1 B

The archived A100 run used the merged SD 1.5 checkpoint at 512 × 512, with 50 DDIM steps, CFG 7.5, and an FP32 VAE. [Checkpoint](https://huggingface.co/Deyo/SEmix/tree/a6d6d9288f88c84b82ee41815419e9ab60154ccc)

```bash
bash tianyi/models/semix_v1_b/run.sh --prompt 'a photo of a bench' --output /outputs/semix_v1_b.png
python3 evaluation/geneval/evaluate.py --model semix_v1_b
```

The archived GenEval100 score is **0.69375**, the macro mean of the single-object and two-object categories in the first 100 prompts.
