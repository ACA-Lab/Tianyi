# Holodayo XL 2.1

Holodayo XL 2.1 is an SDXL model for anime-style text-to-image generation. The launcher downloads the full Diffusers checkpoint from Hugging Face. Both platforms use FP16, 1024 × 1024 images, 28 Euler Ancestral steps and guidance 7. [Published model and recommended settings](https://huggingface.co/yodayo-ai/holodayo-xl-2.1/tree/c14002737ec878c59da83d5657060e0993dfdb24)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to your allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/holodayo_xl_2_1/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/holodayo.png
```

GenEval generates one image for each of the 100 fixed prompts with CPU seeds 42–141. With the same scorer, the rerun scored 0.86875 for C500 and 0.8625 for A100. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model holodayo_xl_2_1
```
