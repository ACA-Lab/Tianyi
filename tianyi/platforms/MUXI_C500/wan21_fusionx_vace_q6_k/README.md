# Wan2.1 FusionX VACE Q6_K on MetaX C500

Wan2.1 FusionX VACE generates a video from a subject image and a prompt.
The shared A100 workflow uses Q6_K weights, eight UniPC steps, the simple
schedule, shift 1, CFG 1 and VACE strength 1. It generates 49 frames at
832 × 480 and 16 fps and encodes the animated WebP as H.264 at CRF 18.
[Model weights](https://huggingface.co/QuantStack/Wan2.1_T2V_14B_FusionX_VACE-GGUF/tree/ed59e6d6299b5483b99bd4f2352b030f473ff09d) ·
[Workflow](../../../models/wan21_fusionx_vace_q6_k/workflow.json)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the assigned card's render node.

Example input · [bear.jpg](../../../models/wan21_fusionx_vace_q6_k/bear.jpg)

```sh
tianyi/platforms/MUXI_C500/wan21_fusionx_vace_q6_k/run.sh \
  --image /workspace/tianyi/models/wan21_fusionx_vace_q6_k/bear.jpg \
  --prompt 'a bear catching a fish' \
  --seed 42 --output /outputs/vace.mp4
```

[VBench-I2V](../../../../evaluation/vbench_i2v/README.md) scores ten
dimensions across 15 images, prompts and seeds. The paired CPU scorer
gave C500 0.86838 and A100 0.86825 on the 49-frame proxy.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan21_fusionx_vace_q6_k
```
