# Tenperformer Butterfly DDPM on MetaX C500

This unconditional DDPM generates 128 × 128 butterfly images. The launcher uses the published FP32 weights, 1,000 DDPM steps and a batch size of up to four. The C500 runtime uses its A100-compatible random generator. [Published checkpoint](https://huggingface.co/tenperformer/butterfly_gen_model_diffusion/tree/2b0b7c1ce6783f45e8af9ba0a1f96a5084c64f81)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/tenperformer_butterfly_diffusion/run.sh --seed 42 --count 1 --output-dir /outputs/tenperformer_butterfly_diffusion
```

The [butterfly evaluation](../../../../evaluation/butterfly/README.md) scores 100 generated images against the 70 original Imageomics test PNGs. Both platforms use CPU scoring with batches of 32 and KID seed 42. The archived FID was 228.0197 on C500 and 228.1597 on A100.

```sh
python3 -m evaluation.butterfly.evaluate_MUXIC500 --model tenperformer_butterfly_diffusion
```
