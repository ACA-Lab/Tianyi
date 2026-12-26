# Phantom Wan 14B FusionX Q6_K on MetaX C500

Phantom Wan animates a subject from a reference image and a prompt. The
[A100 workflow](../../../models/phantom_wan14b_fusionx_q6_k/workflow.json)
uses the same image in both subject slots and generates 25 frames at
832 × 480 and 24 fps. It runs eight UniPC steps with the simple schedule,
CFG 1 and shift 5.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
on a host with AVX-512F and AVX-512DQ support. Set `MUXI_RENDER_DEVICE` to the assigned render node. The first run downloads the [Q6_K weights](https://huggingface.co/QuantStack/Phantom_Wan_14B_FusionX-GGUF)
and the [UMT5 encoder and Wan VAE](https://huggingface.co/Comfy-Org/Wan-2.1).

Example input · [bear.jpg](../../../models/phantom_wan14b_fusionx_q6_k/bear.jpg)

```bash
tianyi/platforms/MUXI_C500/phantom_wan14b_fusionx_q6_k/run.sh \
  --image /workspace/tianyi/models/phantom_wan14b_fusionx_q6_k/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/phantom.mp4
```

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) scores the same
15 image and prompt pairs on CPU. The ten dimensions averaged 0.74798
on C500 and 0.76913 on A100.

```bash
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model phantom_wan14b_fusionx_q6_k
```
