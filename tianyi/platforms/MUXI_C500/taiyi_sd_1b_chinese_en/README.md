# Taiyi Stable Diffusion 1B Chinese-EN v0.1 on MetaX C500

Taiyi Stable Diffusion 1B Chinese-EN v0.1 generates images from Chinese or English prompts.
C500 shares the A100 weights and inference code. The benchmark uses
FP16, 512 × 512 output, 50 PNDM steps, guidance 7.5 and CPU-seeded noise.
[Published checkpoint](https://huggingface.co/IDEA-CCNL/Taiyi-Stable-Diffusion-1B-Chinese-EN-v0.1/tree/edfde337ac61b4647c18c6c15f9b6e704dfd54c0)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/taiyi_sd_1b_chinese_en/run.sh \
  --prompt '晨雾中的湖边木屋' --seed 42 \
  --output /outputs/taiyi_sd_1b_chinese_en/cabin.png
```

Run the same 100 GenEval prompts and seeds as A100.
C500 scored **0.37500** and A100 scored **0.36875**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model taiyi_sd_1b_chinese_en
```
