# SkyReels-V2 I2V 540P Q3_K_S on MetaX C500

SkyReels-V2 animates a reference image from a text prompt. The quantized
ComfyUI workflow generates 49 frames at 832 × 480 and 24 fps. C500 and A100
use 42 steps, guidance 5.0, shift 3.0, the Euler sampler, and tiled VAE decoding.
[Video checkpoint](https://huggingface.co/wsbagnsv1/SkyReels-V2-I2V-14B-540P-GGUF/tree/779be9fe9b780e24db1d8f27799d572eb93235c0) ·
[Wan 2.1 components](https://huggingface.co/Comfy-Org/Wan-2.1/tree/123acf1cc74bccbb9bfff8ac1ee72edc08c2341d/split_files)

## Inference

Build the shared image and select a card using the [C500 setup](../whitebox_cartoonizer/README.md).

Example input · [reference.jpg](../../../models/skyreels_v2_i2v_540p_q3_k_s/reference.jpg)

```sh
bash tianyi/platforms/MUXI_C500/skyreels_v2_i2v_540p_q3_k_s/run.sh \
  --image /workspace/tianyi/models/skyreels_v2_i2v_540p_q3_k_s/reference.jpg \
  --prompt 'A brown bear in the water with a fish in its mouth.' \
  --seed 42 --output /outputs/skyreels.mp4
```

## Evaluation

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model skyreels_v2_i2v_540p_q3_k_s
```

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) generates and
scores 15 clips, one per reference image and prompt. The ten-dimension mean
was **0.760864** for the C500 videos and **0.760402** for the A100 videos
when both were scored on CPU.
