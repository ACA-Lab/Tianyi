# CounterfeitXL on MetaX C500

CounterfeitXL is an SDXL checkpoint for anime-style illustration.
C500 shares the A100 weights and inference code. The benchmark uses
FP16, 512 × 512 output, 50 Euler steps, guidance 7.5 and CPU-seeded noise.
[Published checkpoint](https://huggingface.co/gsdf/CounterfeitXL/tree/4708675873bd09833aabc3fd4cb2de5fcd1726ac)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/counterfeit_xl/run.sh \
  --prompt 'an anime illustration of a seaside train station at dawn' --seed 42 \
  --output /outputs/counterfeit_xl/station.png
```

Run the same 100 GenEval prompts and seeds as A100.
C500 scored **0.81875** and A100 scored **0.80625**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model counterfeit_xl
```
