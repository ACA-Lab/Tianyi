# PRXPixel T2I on MetaX C500

PRXPixel generates images from text directly in pixel space.
The [A100 loader](../../../models/prxpixel_t2i/infer.py) downloads the
[Photoroom weights](https://huggingface.co/Photoroom/prxpixel-t2i/tree/bcd5e63f072257a220c5d0ba039c97657398b1c2) on first use.
Both platforms use BF16 with model CPU offload.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated card.
The runner generates a 1024 × 1024 image in 28 FlowMatch Euler steps
with a shift of 3.0 and guidance of 5.0.

```sh
bash tianyi/platforms/MUXI_C500/prxpixel_t2i/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md)
with seeds 42–141 on the card. The evaluator reports the mean of single-object and
two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model prxpixel_t2i
```
