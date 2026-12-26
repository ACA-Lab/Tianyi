# LTX-Video 0.9.7 Dev Q4_K_M on MetaX C500

This 13B Dev checkpoint animates a reference photograph from a prompt. The shared A100 workflow uses the native 13B Dynamic STG preset, 30 Euler steps with the beta schedule, and first-frame strength 0.8. It writes 97 frames at 768 × 512 and 24 fps as 10 Mbps H.264 video. [Dev checkpoint and VAE](https://huggingface.co/ThePun1sher/ltxv-13b-0.9.7-dev-GGUF/tree/6c1d62ab2f33f8f0dc1fc525153ff73290ffb503) · [Text encoder](https://huggingface.co/comfyanonymous/flux_text_encoders/tree/6af2a98e3f615bdfa612fbd85da93d1ed5f69ef5)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE`.

Example input · [bear.jpg](../../../models/ltxv_097_dev_q4_k_m/bear.jpg)

```sh
tianyi/platforms/MUXI_C500/ltxv_097_dev_q4_k_m/run.sh \
  --image /workspace/tianyi/models/ltxv_097_dev_q4_k_m/bear.jpg \
  --prompt 'a bear in the water' \
  --seed 42 --output /outputs/bear.mp4
```

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) uses the same 15 image and prompt pairs as A100 and scores ten dimensions.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltxv_097_dev_q4_k_m
```
