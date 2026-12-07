# Colage DDPM on MetaX C500

Colage DDPM generates 256 × 256 illustrations without a text prompt. Both platforms use the same published FP32 checkpoint and 1,000 DDPM steps, with one image per call and a seeded generator on the accelerator. [Published checkpoint](https://huggingface.co/Dumoura/ddpm-celebahq-finetuned-colage-2epochs/tree/5534f04b2dc64ad202d940486c9ec07872ed6155)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the model files and writes numbered PNGs to the output directory.

```sh
bash tianyi/platforms/MUXI_C500/ddpm_colage/run.sh --seed 42 --count 1 --output-dir /outputs/colage
```

The [Clean-FID evaluation](../../../../evaluation/clean_fid/README.md) uses 100 generated images from seeds 42 through 141 and 333 reference illustrations. Both platforms score on the CPU with batches of 32. The archived FID was 280.3686 on C500 and 284.1429 on A100. [Reference dataset](https://huggingface.co/datasets/iamkaikai/PEOPLE-ILLUSTRATION-ART/tree/c054c3efe2f3f125bdd7ca7e0207884c5ab0176c)

```sh
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model ddpm_colage
```
