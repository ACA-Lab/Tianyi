# LTX-Video 0.9.8 Distilled Q4_K_M on MetaX C500

The 13B LTX-Video model animates a reference image with a text prompt. The shared A100 workflow runs eight Euler ancestral steps at 768 × 512, then upsamples and refines the clip in four steps with the workflow's fixed refinement seed of 1252. It writes 97 frames at 1280 × 852 and 24 fps. [Published checkpoint and VAE](https://huggingface.co/QuantStack/LTXV-13B-0.9.8-distilled-GGUF/tree/78b86e5a8fb04a3867296a35b83bf1d5c62927c4)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE`.

Example input · [bear.jpg](../../../models/ltxv_098_distilled_q4_k_m/bear.jpg)

```sh
tianyi/platforms/MUXI_C500/ltxv_098_distilled_q4_k_m/run.sh \
  --image /workspace/tianyi/models/ltxv_098_distilled_q4_k_m/bear.jpg \
  --prompt 'A bear in the water' \
  --seed 42 --output /outputs/bear.mp4
```

The [VBench I2V evaluation](../../../../evaluation/vbench_i2v/README.md) generates all 15 clips on C500 and scores the same ten dimensions as A100.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltxv_098_distilled_q4_k_m
```
