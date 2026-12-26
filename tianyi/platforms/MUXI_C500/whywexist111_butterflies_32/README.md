# Whywexist111 Butterfly DDPM 32 on MetaX C500

This unconditional DDPM generates 32 × 32 butterfly images. Both platforms load the published FP32 U-Net and run 1,000 DDPM steps in batches of up to four, with one seeded accelerator generator per image. [Published checkpoint](https://huggingface.co/whywexist111/whywexist111-buterfiles-32/tree/1a17ec0743742b3641261641cb555b0c1fe1f6d0)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/whywexist111_butterflies_32/run.sh --seed 42 --count 1 --output-dir /outputs/whywexist111_butterflies_32
```

The [butterfly evaluation](../../../../evaluation/butterfly/README.md) compares 100 outputs with the 70 original Imageomics test PNGs. Both platforms score on the CPU with batches of 32 and KID seed 42. The archived FID was 365.4188 on C500 and 365.1672 on A100.

```sh
python3 -m evaluation.butterfly.evaluate_MUXIC500 --model whywexist111_butterflies_32
```
