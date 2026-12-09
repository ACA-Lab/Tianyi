# Spider-Verse Diffusion on MetaX C500

Spider-Verse Diffusion is a Stable Diffusion checkpoint for stylized text-to-image generation. C500 shares the A100 pipeline and the same published FP16 components.
Both platforms use 512 × 512 images, 50 PNDM steps, guidance 7.5 and a CPU random generator.
[Published checkpoint](https://huggingface.co/nitrosocke/spider-verse-diffusion/tree/c983e255871e529819475eae9d8458b26f31486d)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/spider_verse_diffusion/run.sh \
  --prompt 'a city skyline at dusk' --seed 42 \
  --output /outputs/spider_verse_diffusion/skyline.png
```

Run the same 100 GenEval prompts and seeds as A100.
C500 scored **0.65** and A100 scored **0.675**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model spider_verse_diffusion
```
