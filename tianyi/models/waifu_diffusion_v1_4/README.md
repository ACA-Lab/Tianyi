# Waifu Diffusion v1.4 E1

```sh
tianyi/models/waifu_diffusion_v1_4/run.sh --prompt "a photo of a bench" --output /outputs/bench.png
python3 -m evaluation.geneval.evaluate --model waifu_diffusion_v1_4
```

The E1 checkpoint contains the UNet, CLIP text encoder and VAE used in the archived run. SD 2 configuration files provide the component definitions. The launcher also fetches the CLIP tokenizer files used in that run. The generated images are 512 × 512 with 50 PNDM steps, v-prediction, guidance 7.5 and CPU generators seeded from 42.

Run `M000793-t2i-04` scored **0.00625** on one A100, with 1 of 80 single-object prompts and 0 of 20 two-object prompts correct. [Author checkpoint](https://huggingface.co/hakurei/waifu-diffusion-v1-4/blob/6b239e9a5f0cdeba45131cde0fade1753179da4f/wd-1-4-anime_e1.ckpt) · [GenEval protocol](../../../evaluation/geneval/README.md)
