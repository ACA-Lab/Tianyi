# DocuGAN on MLU590

DocuGAN generates 64 × 64 grayscale document images from a seeded CPU
latent. The released generator runs in FP32 on MLU590.
[Model and weights](https://huggingface.co/chainyo/DocuGAN/tree/2113ab02792ac730c7352a45f411e48276b7ef56)

```bash
bash tianyi/platforms/MLU_590/docugan/run.sh --seed 42 --output /outputs/docugan.png
```

The evaluator uses seeds 42–98 and all 57 invoices in the fixed
RVL-CDIP-N test subset. It reports FID and KID using the archived
Inception-v3 settings. [Evaluation details](../../../../evaluation/rvlcdn_invoice/)

```bash
python3 evaluation/rvlcdn_invoice/evaluate_MLU590.py --model docugan
```
