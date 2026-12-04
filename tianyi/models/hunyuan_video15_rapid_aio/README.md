# HunyuanVideo 1.5 Rapid AIO

The A100 run used Rapid AIO v1 in ComfyUI. The text-to-video workflow generates 121 frames at 640 × 640 and writes a 16 fps H.264 clip. It uses six ER-SDE steps, the beta scheduler, shift 8 and guidance scale 1. [Checkpoint](https://huggingface.co/Phr00t/HunyuanVideo-1.5-Rapid-AIO/tree/5235cdcd600d6a14367c4794d541dd90df22822c) · [Workflow](workflow.json)

```bash
bash tianyi/models/hunyuan_video15_rapid_aio/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/rapid.mp4
python3 evaluation/vbench_t2v/evaluate.py --model hunyuan_video15_rapid_aio
```

Run `M001540-t2v-07` scored **0.652158** across 16 dimensions on the 15 frozen prompts. [VBench evaluation](../../../evaluation/vbench_t2v/README.md)
