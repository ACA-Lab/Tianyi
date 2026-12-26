# Yulet1de HentaiDiffusion on MetaX C500

[Yulet1de HentaiDiffusion](https://huggingface.co/yulet1de/hentaidiffusion) is a Stable Diffusion checkpoint for illustrations. The runner fetches its UNet, CLIP encoder, VAE and PNDM scheduler from Hugging Face.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned card. The runner reads the
[A100 configuration](../../../models/yulet1de_hentaidiffusion/config.json) for
512 × 512 images, 50 PNDM steps and guidance 7.5.

```sh
bash tianyi/platforms/MUXI_C500/yulet1de_hentaidiffusion/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one image for
each of the first 100 prompts. Both platforms use a CPU generator with
seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model yulet1de_hentaidiffusion
```
