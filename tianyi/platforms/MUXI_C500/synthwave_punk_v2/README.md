# SynthwavePunk v2 on MetaX C500

SynthwavePunk v2 is a Stable Diffusion checkpoint for synthwave and
cyberpunk illustrations. C500 shares the A100 inference code. Both
platforms use FP16, 512 × 512 images, 50 PNDM steps, guidance 7.5 and
CPU-seeded noise.
[Published checkpoint](https://huggingface.co/ItsJayQz/SynthwavePunk-v2/tree/2dbc6632dd99973fc32799fbe8d0f9c58b6f8bda)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/synthwave_punk_v2/run.sh \
  --prompt 'a neon lit city street at night' --seed 42 \
  --output /outputs/synthwave_punk_v2/street.png
```

Run the same 100 GenEval prompts and seeds as A100. Using the same
scorer, C500 scored **0.68125** and A100 scored **0.67500**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model synthwave_punk_v2
```
