# MeinaMix v11 on MetaX C500

MeinaMix v11 is a Stable Diffusion checkpoint for anime illustrations.
C500 and A100 use the same FP16 components, 512 × 512 output, 50 PNDM
steps, guidance scale 7.5 and a seeded CPU generator.
[Published checkpoint](https://huggingface.co/Meina/MeinaMix_V11/tree/2db85a2712983313dfe3e251f81e0023d775ee0a)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/meina_mix_v11/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/meina_mix_v11/bench.png
```

Run the same 100 GenEval prompts and seeds as A100.
C500 scored **0.74375** and A100 scored **0.73125**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model meina_mix_v11
```
