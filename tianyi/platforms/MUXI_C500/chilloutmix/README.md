# ChilloutMix on MetaX C500

ChilloutMix is a Stable Diffusion checkpoint for photorealistic text-to-image generation. C500 shares the A100 pipeline and the same published FP16 components.
Both platforms use 512 × 512 images, 50 PNDM steps, guidance 7.5 and a CPU random generator.
[Published checkpoint](https://huggingface.co/emilianJR/chilloutmix_NiPrunedFp32Fix/tree/4688d3087e95035d798c2b65cc89eeefcb042906)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/chilloutmix/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/chilloutmix/bench.png
```

Run the same 100 GenEval prompts and seeds as A100.
C500 scored **0.74375** and A100 scored **0.76875**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model chilloutmix
```
