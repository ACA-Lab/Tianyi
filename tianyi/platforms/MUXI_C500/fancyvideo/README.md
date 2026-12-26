# FancyVideo T2V on MetaX C500

FancyVideo generates a reference image from text and animates it with a
motion module and 3D CV-VAE. The C500 runner uses the [A100 configuration](../../../models/fancyvideo/config.json)
and PyTorch scaled dot product attention. Both stages use FP16, 25 DDIM
steps, guidance 7.5 and the same seed. The CV-VAE samples the reference
image latent separately, so the seed alone does not fix every frame.

## Generate a video

Use the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated render node. On the first run,
the launcher downloads [BirdL/FancyVideo](https://huggingface.co/BirdL/FancyVideo/tree/5803b2301e082296b71191a6165bbb67d9b0b42b)
and [Realistic Vision V5.1](https://huggingface.co/SG161222/Realistic_Vision_V5.1_noVAE/tree/1e9f017a7b1eaefb63a1900ea6c5953d2739fd21).
Run from the repository root.

```sh
bash tianyi/platforms/MUXI_C500/fancyvideo/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 \
  --output /outputs/fancyvideo/swimming.mp4
```

## Supplementary VBench evaluation

The [15 VBench prompts](../../../../evaluation/vbench_t2v/fixtures.json)
use seeds 42–56. With `video_length=16`, CV-VAE produces 61 frames at
512 × 512 and 8 fps. The [CPU evaluator](../../../../evaluation/vbench_t2v/README.md)
uses each complete clip and averages 16 dimensions. This supplementary
result falls outside the 16-decoded-frame B1 protocol.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model fancyvideo
```

With both sets of clips scored on CPU, the supplementary VBench mean was
**0.68376** on C500 and **0.67091** on A100.
