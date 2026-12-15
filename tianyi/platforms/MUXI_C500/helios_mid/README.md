# Helios-Mid on MetaX C500

[Helios-Mid](https://huggingface.co/BestWishYsh/Helios-Mid) generates a video in three pyramid stages. The [A100 configuration](../../../models/helios_mid/config.json) uses two denoising steps per stage, guidance 4 and sequential CPU offload with BF16 weights.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads the checkpoint. The result is a 33-frame clip at 448 × 256 and 16 fps.

```sh
bash tianyi/platforms/MUXI_C500/helios_mid/run.sh \
  --prompt "a person swimming in ocean" --seed 42 --output /outputs/swimmer.mp4
```

## Evaluation

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) averages 16 dimensions across 15 clips. Seeds 42–56 control the initial latents on CPU. The pipeline draws additional noise on the device between stages, so repeated runs can differ.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model helios_mid
```
