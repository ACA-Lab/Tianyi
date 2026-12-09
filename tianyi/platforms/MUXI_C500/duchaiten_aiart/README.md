# DucHaiten AIart on MetaX C500

DucHaiten AIart is a Stable Diffusion checkpoint for text-to-image generation. C500 shares the A100 pipeline and the author's published FP16 components.
Both platforms use the author's DPM++ 2S Ancestral Karras sampler and negative prompt. The defaults are 512 × 512, 20 steps, guidance 7.5 and a GPU random generator.
[Published checkpoint](https://huggingface.co/DucHaiten/DucHaitenAIart/tree/6610784a2ca1a19fc06479ce13853e4a7a3f2687)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/duchaiten_aiart/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/duchaiten_aiart/bench.png
```

Run the same 100 GenEval prompts and seeds as A100.
C500 scored **0.64375** and A100 scored **0.61875**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model duchaiten_aiart
```
