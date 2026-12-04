# BizGen SPO

The archived single-A100 run uses the SPO checkpoint in FP16 with its Euler scheduler, 50 denoising steps, CFG 7.5 and 512 × 512 output. [Model](https://huggingface.co/PYY2001/BizGen/tree/daf08c54e880b5e503b4bc41d0d1b51b115c354f/spo) · [Sampling settings](config.json)

```bash
bash tianyi/models/bizgen/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bizgen.png
python3 evaluation/geneval/evaluate.py --model bizgen
```

Run `M001616-t2i-01` scored **0.84375** on GenEval100. [Evaluation](../../../evaluation/geneval/README.md)
