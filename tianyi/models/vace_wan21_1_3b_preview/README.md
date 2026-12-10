# VACE-Wan2.1-1.3B-Preview

Animate a subject reference image with the original VACE Preview model. The native WanVace pipeline takes one subject reference per prompt and generates 81 frames at 480 × 832 and 16 fps. The recorded one-A100 run used UniPC, 50 steps, shift 16, guidance scale 5 and model offload. VACE keeps the transformer and VAE weights in FP32, stores UMT5 in BF16 and runs the denoising loop under BF16 autocast. [VACE Preview weights](https://huggingface.co/ali-vilab/VACE-Wan2.1-1.3B-Preview/tree/c76cda849bfb74d563b95f3db039421e9df2a570) · [VACE source](https://github.com/ali-vilab/VACE/tree/48eb44f1c4be87cc65a98bff985a26976841e9f3)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/vace_wan21_1_3b_preview/run.sh --image /workspace/tianyi/models/vace_wan21_1_3b_preview/bear.jpg --prompt 'a brown bear catching a fish' --seed 42 --output /outputs/sample.mp4
```

All 15 archived outputs decoded. The mean over ten VBench-I2V dimensions was **0.754664**. [Evaluation protocol](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model vace_wan21_1_3b_preview
```
