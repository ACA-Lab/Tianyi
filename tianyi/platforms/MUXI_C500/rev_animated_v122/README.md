# ReV Animated v1.2.2 on MetaX C500

ReV Animated is a Stable Diffusion 1.5 checkpoint for illustrated scenes and
portraits. The first run downloads the [FP16 checkpoint](https://huggingface.co/s6yx/ReV_Animated/tree/e77d9937e1d3772579eb9f94f415f2a69b517e49/rev_1.2.2)
from Hugging Face and the [pipeline configuration](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5)
from ModelScope.

## Inference

Use the shared `tianyi:muxic500` image and set `MUXI_RENDER_DEVICE` to your card's
render node. The [A100 entry point](../../../models/rev_animated_v122/infer.py)
loads the checkpoint's CLIP encoder, U-Net and VAE in FP16. It generates a
512 × 512 image in 50 DDIM steps with guidance 7.5 and an empty negative prompt.

```sh
bash tianyi/platforms/MUXI_C500/rev_animated_v122/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/rev_animated_v122/bench.png
```

## Evaluation

Generate one image for each of the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md)
using CPU seeds 42–141. The score averages single-object and two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model rev_animated_v122
```
