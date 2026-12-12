# Karlo v1 Alpha on MetaX C500

Karlo maps a text prompt to an image embedding, decodes it into a small
image and increases the resolution to 512 × 512. The [A100 loader](../../../models/karlo_v1_alpha/infer.py)
downloads the six [UnCLIP components](https://huggingface.co/kakaobrain/karlo-v1-alpha/tree/5ee45298e0956749e621bcb30c799a0b599afa83)
on first use and runs them in FP16 on C500.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated card.
The prior uses 25 steps at guidance 4.0, the decoder uses 50 steps at
guidance 7.5 and super-resolution takes 7 steps.

```sh
bash tianyi/platforms/MUXI_C500/karlo_v1_alpha/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md)
with CPU seeds 42–141. The evaluator reports the mean of single-object and
two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model karlo_v1_alpha
```
