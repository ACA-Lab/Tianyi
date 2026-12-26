# DocuGAN on MetaX C500

DocuGAN is an unconditional GAN that generates 64 × 64 grayscale invoice images. Both platforms load the same Hugging Face generator, draw the latent on the CPU with the requested seed and run the generator in FP32. [Published checkpoint](https://huggingface.co/chainyo/DocuGAN/tree/2113ab02792ac730c7352a45f411e48276b7ef56)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/docugan/run.sh --seed 42 --output /outputs/docugan.png
```

The [RVL-CDIP-N evaluation](../../../../evaluation/rvlcdn_invoice/README.md) compares 57 generated images with the 57 test invoices using Inception-v3 FID and KID. The archived FID was 254.2588 on C500 and 254.1427 on A100.

```sh
python3 -m evaluation.rvlcdn_invoice.evaluate_MUXIC500 --model docugan
```
