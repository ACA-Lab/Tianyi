# SD Anime Futuristic Armor on MetaX C500

This Stable Diffusion 1.5 checkpoint draws anime-style robots and futuristic
armor. The runner downloads [JhsnT_Style4_step_5000.ckpt](https://huggingface.co/Akumetsu971/SD_Anime_Futuristic_Armor/tree/82964ba7cadc866b6b061c980b7bff3ac0b0bbec),
the [SD 1.5 configuration](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5)
and [CLIP](https://huggingface.co/unsloth/FLUX.1-schnell). It uses the
checkpoint's VAE and the [A100 sampler settings](../../../models/sd_anime_futuristic_armor/config.json)
to generate 512 × 512 images in FP16 with 20 DDIM steps, guidance 7.5 and eta 0.

## Generate an image

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
from the repository root and set `MUXI_RENDER_DEVICE` to your assigned
render node. The author recommends comma-separated tags.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
bash tianyi/platforms/MUXI_C500/sd_anime_futuristic_armor/run.sh \
  --prompt 'robot, full_armor, glowing_eyes, cityscape, night' --seed 42 \
  --output /outputs/sd_anime_futuristic_armor/robot.png
```

## Evaluate on GenEval

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged with device seeds 42–141. The CPU evaluator reports the mean of
single-object and two-object accuracy. Both platforms scored 0.30625, with
41 of 80 single-object prompts and 2 of 20 two-object prompts correct.
The device generators produced different initial noise for the same seeds,
and four prompts received different judgments.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sd_anime_futuristic_armor
```
