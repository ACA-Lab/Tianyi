# DocuGAN on Ascend 910B

Generate a 64 × 64 grayscale document with [DocuGAN](https://huggingface.co/chainyo/DocuGAN).

```bash
bash tianyi/platforms/Ascend_910B/docugan/run.sh --seed 42 --output /outputs/docugan/sample.png
```

Measure FID and KID against the 57 invoices in the [RVL-CDIP-N test split](https://huggingface.co/datasets/jordyvl/RVL-CDIP-N).

```bash
python3 evaluation/rvlcdn_invoice/evaluate_ascend910b.py --model docugan
```
