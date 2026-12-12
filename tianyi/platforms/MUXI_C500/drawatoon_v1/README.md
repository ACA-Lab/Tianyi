# Drawatoon v1 on MetaX C500

Drawatoon generates cartoon illustrations from text. The [A100 loader](../../../models/drawatoon_v1/infer.py)
downloads the [published weights](https://huggingface.co/fumeisama/drawatoon-v1/tree/7cc95bd28a2e5d7dc25da27e768dad8acc04b77d) on first use.
The shared image includes the author's PixArt transformer. For text-only
requests, it uses empty text boxes, character boxes and reference lists.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated card.
The runner generates one 512 × 512 image in BF16 with 30 DPM-Solver++
steps, guidance 4.5 and the [same negative prompt as A100](../../../models/drawatoon_v1/config.json).

```sh
bash tianyi/platforms/MUXI_C500/drawatoon_v1/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md)
with seeds 42–141. The evaluator reports the mean of single-object and
two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model drawatoon_v1
```
