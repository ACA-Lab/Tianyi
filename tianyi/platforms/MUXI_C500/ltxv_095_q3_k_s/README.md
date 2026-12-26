# LTXV 0.9.5 Q3_K_S on MetaX C500

LTX-Video animates a reference image from a text prompt. The shared A100 workflow runs the Q3_K_S denoiser with 30 Euler steps and guidance 3 to generate 97 frames at 768 × 512. ComfyUI saves an animated WebP, and the launcher writes a 24 fps H.264 video. [Published weights](https://huggingface.co/city96/LTX-Video-0.9.5-gguf/tree/bf43fb5d0e340b5791bdf217f785a418770d281b)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE`.

Example input · [bear.jpg](../../../models/ltxv_095_q3_k_s/bear.jpg)

```sh
tianyi/platforms/MUXI_C500/ltxv_095_q3_k_s/run.sh \
  --image /workspace/tianyi/models/ltxv_095_q3_k_s/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/bear.mp4
```

The [VBench I2V evaluation](../../../../evaluation/vbench_i2v/README.md) uses the same 15 reference images, prompts and seeds as A100 and averages the ten dimension scores.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltxv_095_q3_k_s
```
