# Ditto

Edit a video with Ditto's global LoRA and the native Wan2.1-VACE-14B pipeline on one A100. The input has 73 frames. The pipeline edits at 832 × 480 in BF16 with 50 steps, CFG 5 and sigma shift 5, then writes a 20 fps video. [Ditto checkpoint](https://huggingface.co/QingyanBai/Ditto_models/tree/b0337f21b1660758e843206d7c94574edc75afc2) · [Inference source](https://github.com/EzioBy/Ditto/tree/4b1c86eee134d1f1e8c3db35a4eef750cec13f16)

Example input · [road-motion.mp4](road-motion.mp4)

```sh
bash tianyi/models/ditto/run.sh --video /workspace/tianyi/models/ditto/road-motion.mp4 --prompt 'Convert the video to a watercolor style' --seed 42 --output /outputs/edited.mp4
```

[IVEBench Short diagnostic](../../../evaluation/ivebench_ditto/README.md)
