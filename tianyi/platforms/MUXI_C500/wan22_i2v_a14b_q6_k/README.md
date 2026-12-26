# Wan2.2 I2V A14B Q6_K on MetaX C500

Wan2.2 animates a still image from a text prompt. This workflow uses the
QuantStack Q6_K high- and low-noise checkpoints with 40 UniPC steps, guidance
3.5, and flow shift 3. It saves an 832 × 480 MP4 with 81 frames at 16 fps.
Denoising uses FP16 and the Wan VAE uses BF16 on both platforms.
[QuantStack checkpoints](https://huggingface.co/QuantStack/Wan2.2-I2V-A14B-GGUF/tree/6c6717459277b9cd1f72579d78a0fd62a79e57dc)
· [Wan 2.1 encoders and VAE](https://huggingface.co/Comfy-Org/Wan-2.1/tree/123acf1cc74bccbb9bfff8ac1ee72edc08c2341d)

[Build the shared image](../README.md#setup) from the repository root. The launcher downloads the pinned weights.

Example input · [bear.jpg](../../../models/wan22_i2v_a14b_q6_k/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/wan22_i2v_a14b_q6_k/run.sh \
  --image /workspace/tianyi/models/wan22_i2v_a14b_q6_k/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/wan22-i2v.mp4
```

Run VBench-I2V on the same 15 reference images, prompts, and seeds used on
A100. The evaluation scores all ten dimensions on CPU. With BF16 VAE
decoding on both platforms, the mean score was 0.851489 on A100 and
0.871773 on C500.
[VBench-I2V setup](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan22_i2v_a14b_q6_k
```
