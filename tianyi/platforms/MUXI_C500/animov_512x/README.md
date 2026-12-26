# Animov 512x on MetaX C500

[Animov 512x](https://huggingface.co/strangeman3107/animov-512x/tree/99b47714abed5d96c1ca9edc640f511b60ca579d)
generates short anime clips from text. The first run downloads the FP16
checkpoint. C500 uses eager attention with a causal mask in CLIP.

## Inference

[Build the shared image and select a card](../README.md#setup), then run
from the repository root. The script adds `anime, ` to the prompt.

```sh
bash tianyi/platforms/MUXI_C500/animov_512x/run.sh \
  --prompt "a person swimming in the ocean" --seed 42 --output /outputs/swimmer.mp4
```

The [A100 settings](../../../models/animov_512x/config.json) use 15 DDIM steps
and guidance 7.5. The output contains eight 256 × 256 frames at 8 fps.

## Evaluation

Generate one clip per [VBench prompt](../../../../evaluation/vbench_t2v/README.md)
and average the 16 dimension scores.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model animov_512x
```
