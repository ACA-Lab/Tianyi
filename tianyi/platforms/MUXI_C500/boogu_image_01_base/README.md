# Boogu Image 0.1 Base on MetaX C500

Boogu Image 0.1 Base uses Qwen3-VL to condition image generation on text.
The [A100 loader](../../../models/boogu_image_01_base/infer.py) downloads the
[Boogu weights](https://huggingface.co/Boogu/Boogu-Image-0.1-Base/tree/334ad7e5c6343d33308b306127e047b133e86926) and runs the BF16 components with model CPU offload.
C500 uses Boogu's attention and the same SwiGLU implementation as Boogu Turbo on C500.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated card.
The runner generates a 2048 × 2048 image in 50 FlowMatch Euler steps with
text guidance 4, an empty negative instruction and no prompt rewriting.

```sh
bash tianyi/platforms/MUXI_C500/boogu_image_01_base/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md)
with seeds 42–141. The evaluator reports the mean of single-object and
two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model boogu_image_01_base
```
