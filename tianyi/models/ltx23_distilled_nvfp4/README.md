# LTX-2.3 22B Distilled NVFP4

The ComfyUI workflow generates 33 frames at 576 × 320 and 24 fps with audio. It uses eight Euler ancestral CFG++ steps, the LTX scheduler, guidance scale 1 and tiled decoding on the CPU. The A100 run used eager NVFP4 dequantization. [Checkpoint](https://huggingface.co/protoLabsAI/LTX-2.3-22B-distilled-NVFP4/tree/9901f20df6a9776fc774b662bdfac40fb411915d) · [Workflow](workflow.json)

```bash
bash tianyi/models/ltx23_distilled_nvfp4/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx.mp4
python3 evaluation/vbench_t2v/evaluate.py --model ltx23_distilled_nvfp4
```

Run `M001604-ltx23-nvfp4-t2v15-20261125` scored **0.6206045555924169** across 16 VBench dimensions on 15 prompts, with one clip per prompt. VBench scores the video stream. [Evaluation](../../../evaluation/vbench_t2v/README.md)
