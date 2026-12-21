# ChenkinNoob XL v0.2 on MetaX C500

ChenkinNoob XL v0.2 is an SDXL checkpoint for anime-style illustration.
C500 uses the A100 loader and the checkpoint's FP16 model components.
Both platforms use 1024 × 1024 images, 28 Euler steps, and guidance 5.5.
[Published checkpoint](https://huggingface.co/ChenkinLab/ChenkinNoob-XL-V0.2/tree/95ce96bf86c51fcd93816e1234dbfeedf8226c53) · [SDXL base configuration](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

## Inference

```sh
bash tianyi/platforms/MUXI_C500/chenkinnoob_xl_v0_2/run.sh \
  --prompt 'an illustration of a red fox beside a forest stream' --seed 42 \
  --output /outputs/chenkinnoob_xl_v0_2/fox.png
```

## Evaluation

Generate images on C500 with the same 100 prompts and seeds as A100.
GenEval runs the detector on CPU.
C500 scored **0.51875** and A100 scored **0.51250**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model chenkinnoob_xl_v0_2
```
