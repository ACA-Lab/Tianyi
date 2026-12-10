# BK-SDM Tiny on MetaX C500

BK-SDM Tiny uses a compact distilled U-Net for Stable Diffusion text-to-image generation. Both platforms load the same published FP16 components.
C500 shares the A100 pipeline with 512 × 512 images, 50 PNDM steps, guidance 7.5 and CPU-generated noise.
[Published checkpoint](https://huggingface.co/nota-ai/bk-sdm-tiny/tree/0364108e53b7f7f4d2585e817a0b7a83dc261cfa)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/bk_sdm_tiny/run.sh \
  --prompt 'a ceramic cup on a wooden table' --seed 42 \
  --output /outputs/bk_sdm_tiny/cup.png
```

Run the same 100 GenEval prompts and seeds as A100.
C500 scored **0.55625** and A100 scored **0.55**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model bk_sdm_tiny
```
