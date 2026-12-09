# DreamShaper 8 on MetaX C500

DreamShaper 8 is a Stable Diffusion checkpoint for text-to-image generation. C500 shares the A100 pipeline and the same published FP16 components.
Both platforms use 512 × 512 images, 50 DEIS multistep updates, guidance 7.5 and a CPU random generator.
[Published checkpoint](https://huggingface.co/Lykon/dreamshaper-8/tree/a7e52b98680b1ba8ff7bce97c7f9f2e2e5337917)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/dreamshaper_8/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/dreamshaper_8/bench.png
```

Run the same 100 GenEval prompts and seeds as A100.
C500 scored **0.8** and A100 scored **0.775**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model dreamshaper_8
```
