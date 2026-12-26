# FFXIV Cinematic Style v1.1 on MetaX C500

FFXIV Cinematic Style v1.1 is a Stable Diffusion checkpoint for game-style
illustration. Both platforms load the v1.1 checkpoint and the OpenAI
CLIP ViT-L/14 used for A100 acceptance. GenEval uses FP16, 512 × 512,
50 PNDM steps, guidance 7.5 and a CPU generator.
[Published checkpoint](https://huggingface.co/herpritts/FFXIV-Style/tree/e87c980c35f6a9f22eb73d255c92ae8b110ea65f)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/ffxiv_cinematic_style/run.sh \
  --prompt 'a cinematic illustration of a knight by a river at dawn' --seed 42 \
  --output /outputs/ffxiv_cinematic_style/knight.png
```

Run the same 100 GenEval prompts and seeds as A100.
Both platforms scored **0.66875**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ffxiv_cinematic_style
```
