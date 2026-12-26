# Wan2.2 Animate Q6_K on MetaX C500

Wan2.2 Animate turns a reference image and a text prompt into a short video.
The [A100 workflow](../../../models/wan22_animate_q6_k/workflow.json) runs
30 Euler steps with the simple schedule, guidance 1 and flow shift 8.
It saves 33 frames at 480 × 832 and 16 fps.

[Build the shared image](../README.md#setup). The launcher downloads the
[Q6_K checkpoint](https://huggingface.co/QuantStack/Wan2.2-Animate-14B-GGUF/tree/33c51bb84d4e70ffc0d088aeb6068d40d9446fa3)
and [Wan text encoder and VAE](https://huggingface.co/Comfy-Org/Wan-2.1/tree/123acf1cc74bccbb9bfff8ac1ee72edc08c2341d).

Example input · [bear.jpg](../../../models/wan22_animate_q6_k/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/wan22_animate_q6_k/run.sh \
  --image /workspace/tianyi/models/wan22_animate_q6_k/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/wan22-animate.mp4
```

[VBench-I2V](../../../../evaluation/vbench_i2v/README.md) generates one clip
for each of the 15 A100 image and prompt pairs. The mean across all ten
dimensions was 0.747532 on A100 and 0.767556 on C500.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan22_animate_q6_k
```
