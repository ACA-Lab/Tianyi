# LTX 2.3 10Eros v1 GGUF on MetaX C500

10Eros animates an image from a text prompt and saves video and audio in one
MP4. The Q4_K_M denoiser runs in BF16 for 30 Euler ancestral CFG++ steps with
guidance 4. The shared workflow writes 33 frames at 576 × 320 and 24 fps.
[10Eros checkpoint](https://huggingface.co/vantagewithai/LTX2.3-10Eros-GGUF/tree/177b526189aedc6710cc5c270bd744ae16a655bd)
· [LTX components](https://huggingface.co/vantagewithai/LTX-2.3-Split/tree/19b5cb852323093735bfe1081a037cdf0ccea71e)

[Build the shared image](../README.md#setup) from the repository root and set the render node for
your C500. The launcher downloads the published weights.

Example input · [bear.jpg](../../../models/ltx_10eros_v1_gguf/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/ltx_10eros_v1_gguf/run.sh \
  --image /workspace/tianyi/models/ltx_10eros_v1_gguf/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/10eros.mp4
```

The evaluation downloads the official VBench condition images and runs the
same 15 image, prompt and seed combinations as A100. It scores video on CPU
across ten dimensions. [VBench I2V setup](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx_10eros_v1_gguf
```
