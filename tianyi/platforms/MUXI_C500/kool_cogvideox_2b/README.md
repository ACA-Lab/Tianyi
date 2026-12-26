# KoolCogVideoX-2B on MetaX C500

KoolCogVideoX-2B generates a video from a text prompt. The [A100 configuration](../../../models/kool_cogvideox_2b/config.json) uses FP16, 50 DDIM steps, guidance 6 and a tiled, sliced VAE. Each clip contains 49 frames at 720 × 480 and 8 fps.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The runner downloads the [checkpoint](https://huggingface.co/bertjiazheng/KoolCogVideoX-2b) on first use.

```sh
bash tianyi/platforms/MUXI_C500/kool_cogvideox_2b/run.sh \
  --prompt "A person swimming in the ocean" --seed 42 --output /outputs/swimmer.mp4
```

## Evaluation

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) generates 15 clips using device seeds 42–56. The final score averages all 16 dimensions, including scene recognition on CPU.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model kool_cogvideox_2b
```
