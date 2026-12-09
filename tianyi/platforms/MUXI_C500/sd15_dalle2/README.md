# SD 1.5 DALLE-2 on MetaX C500

SD 1.5 DALLE-2 is a Stable Diffusion 1.5 checkpoint for generating images from text.
C500 uses the same inference code and weights as A100. The text encoder
and U-Net run in FP16, and the bundled VAE decodes in FP32. Both platforms
use 512 × 512 output, 50 PNDM steps, guidance 7.5 and CPU-seeded noise.
[Published checkpoint](https://huggingface.co/snwy/SD1.5-DALLE-2/tree/c23b1a1143e33a4cffbaa0f904342f829ffce29a)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/sd15_dalle2/run.sh \
  --prompt 'a photograph of a teapot on a kitchen windowsill' --seed 42 \
  --output /outputs/sd15_dalle2/teapot.png
```

Run the same 100 GenEval prompts and seeds as A100.
Both platforms scored **0.69375**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sd15_dalle2
```
