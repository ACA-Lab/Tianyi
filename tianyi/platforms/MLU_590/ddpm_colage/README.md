# DDPM Colage on MLU590

DDPM Colage is a CelebA-HQ diffusion model fine-tuned for illustration. It generates 256×256 images from noise. The A100 and MLU590 runners use the same checkpoint and run the DDPM scheduler for 1,000 steps. [Checkpoint](https://huggingface.co/Dumoura/ddpm-celebahq-finetuned-colage-2epochs/tree/5534f04b2dc64ad202d940486c9ec07872ed6155)

```bash
bash tianyi/platforms/MLU_590/ddpm_colage/run.sh --seed 42 --count 1 --output-dir /outputs/ddpm_colage
```

```bash
python3 evaluation/clean_fid/evaluate_MLU590.py --model ddpm_colage
```

Clean-FID compares 100 generated images with the 333 images in the [People Illustration Art training split](https://huggingface.co/datasets/iamkaikai/PEOPLE-ILLUSTRATION-ART/tree/c054c3efe2f3f125bdd7ca7e0207884c5ab0176c). [Dataset and scoring](../../../../evaluation/clean_fid/README.md)
