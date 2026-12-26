# DocuGAN on RVL-CDIP-N invoices

```bash
python3 evaluation/rvlcdn_invoice/evaluate.py --model docugan
```

On MetaX C500, set `MUXI_RENDER_DEVICE` and use the same 57 reference images and seeds.

```bash
python3 -m evaluation.rvlcdn_invoice.evaluate_MUXIC500 --model docugan
```

The reference set contains every invoice in the [RVL-CDIP-N test split](https://huggingface.co/datasets/jordyvl/RVL-CDIP-N/tree/ddb0790ab02248267a37192dcbc741258601d758), assembled for out-of-distribution document evaluation by Larson et al. The 57 generated grayscale images use seeds 42–98. [RVL-CDIP-N paper](https://openreview.net/forum?id=uDlkiCI5N7Y)

The evaluator compares 2,048-dimensional ImageNet Inception-v3 features after grayscale-to-RGB conversion, bilinear resize to 299 × 299 and ImageNet normalization. The archived results were **FID 254.142731** with diagonal covariance regularization of 1e-6 and **KID 0.251861** using the cubic-kernel U-statistic. These estimates describe a small curated comparison against the published reference set.
