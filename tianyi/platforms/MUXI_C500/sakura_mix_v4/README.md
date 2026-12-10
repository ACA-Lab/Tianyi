# SakuraMix v4 on MetaX C500

SakuraMix v4 is a Stable Diffusion checkpoint for anime-style illustrations.
Both platforms use FP16, 512 × 512 output, 50 DDIM steps, guidance 7.5
and a seeded CPU generator. The launcher loads the checkpoint with the pinned
[SD 1.5 pipeline configuration](<https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5/files?Revision=dc983240dd78d8251f6bbad75fd837e54006b3cc>).
[Published checkpoint](https://huggingface.co/natsusakiyomi/SakuraMix/tree/bd32c3deffb3a1633fbba81977df8064f1307f5b)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/sakura_mix_v4/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/sakura_mix_v4/bench.png
```

Run the same 100 GenEval prompts and seeds as A100.
C500 scored **0.725** and A100 scored **0.7**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sakura_mix_v4
```
