# DocuGAN

Generate an unconditional 64 × 64 grayscale invoice image from a seeded CPU latent and the [released DocuGAN generator](https://huggingface.co/chainyo/DocuGAN).

```bash
bash tianyi/models/docugan/run.sh --seed 42 --output /outputs/docugan.png
```

The [RVL-CDIP-N evaluation](../../../evaluation/rvlcdn_invoice/) uses the same generator on one A100.
