# OctaFuzz

The archived A100 run used the merged SD 1.5 checkpoint `OctaFuzz.safetensors` at 512 × 512, with 50 DDIM steps, CFG 7.5, and an FP16 VAE. [Checkpoint](https://huggingface.co/Lucetepolis/OctaFuzz/tree/401f79c15a08c7b33dddfb067ff94efdcac12ef3)

```bash
bash tianyi/models/octafuzz/run.sh --prompt 'a photo of a bench' --output /outputs/octafuzz.png
python3 evaluation/geneval/evaluate.py --model octafuzz
```

The archived GenEval100 score is **0.64375**, the macro mean of the single-object and two-object categories in the first 100 prompts.
