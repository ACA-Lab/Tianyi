# Phantom-Wan 1.3B on MetaX C500

Phantom-Wan generates a video from a text prompt and a subject reference image. It uses the same BF16 weights and native 50-step UniPC sampler as A100, with shift 5, image guidance 5 and text guidance 7.5. The output is an 832 × 480 MP4 with 81 frames at 16 fps. [Phantom checkpoint](https://huggingface.co/bytedance-research/Phantom/tree/926cb19b8273d3841edcf905ca4ddb57f8e43207) · [Wan text encoder and VAE](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B/tree/37ec512624d61f7aa208f7ea8140a131f93afc9a)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

Example input · [bear.jpg](../../../models/phantom_wan_1_3b/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/phantom_wan_1_3b/run.sh \
  --image /workspace/tianyi/models/phantom_wan_1_3b/bear.jpg \
  --prompt 'A brown bear walks through shallow water' \
  --seed 42 --output /outputs/phantom_wan_1_3b/sample.mp4
```

The [VBench I2V evaluation](../../../../evaluation/vbench_i2v/README.md) uses 15 official image and prompt pairs and reports the mean of ten dimensions. The archived scores were 0.809951 on C500 and 0.825596 on A100.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model phantom_wan_1_3b
```
