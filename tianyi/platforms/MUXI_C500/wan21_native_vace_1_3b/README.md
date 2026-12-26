# Wan2.1 VACE 1.3B on MetaX C500

Wan2.1 VACE generates a video from a subject reference image and a prompt. Both platforms use the native BF16 checkpoint and the author CLI with model offload, 50 UniPC steps, shift 16 and guidance 5. The output is 81 frames at 832 × 480 and 16 fps. [Published checkpoint](https://huggingface.co/Wan-AI/Wan2.1-VACE-1.3B/tree/574e6a744642ce3bee319afc31496b88bde8aac4)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

Example input · [bear.jpg](../../../models/wan21_native_vace_1_3b/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/wan21_native_vace_1_3b/run.sh \
  --image /workspace/tianyi/models/wan21_native_vace_1_3b/bear.jpg \
  --prompt 'a bear catching a fish' \
  --seed 42 --output /outputs/sample.mp4
```

The [VBench-I2V benchmark](../../../../evaluation/vbench_i2v/README.md) uses the same 15 reference images, prompts and seeds. The mean across ten dimensions was 0.746620 on C500 and 0.737794 on A100.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan21_native_vace_1_3b
```
