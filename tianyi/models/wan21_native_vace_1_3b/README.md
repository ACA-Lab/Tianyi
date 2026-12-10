# Wan2.1-VACE-1.3B

Generate a video from a subject reference image and a text prompt using the Wan2.1 author CLI. The recorded one-A100 run used the native 1.3B checkpoint, model offload, 50 UniPC steps, shift 16 and guidance scale 5. It produced 81 frames at 832 × 480 and 16 fps. Each request starts the author CLI with its own seed and passes the reference through `--src_ref_images`. [Native model](https://huggingface.co/Wan-AI/Wan2.1-VACE-1.3B/tree/574e6a744642ce3bee319afc31496b88bde8aac4) · [Wan2.1 source](https://github.com/Wan-Video/Wan2.1/tree/9737cba9c1c3c4d04b33fcad41c111989865d315)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/wan21_native_vace_1_3b/run.sh --image /workspace/tianyi/models/wan21_native_vace_1_3b/bear.jpg --prompt 'a bear catching a fish' --seed 42 --output /outputs/sample.mp4
```

All 15 archived outputs decoded. The mean over ten VBench-I2V dimensions was **0.7377938305230441**. [Evaluation protocol](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model wan21_native_vace_1_3b
```
