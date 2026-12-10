# LTX-2.3 Relight

M001109 takes a 33-frame, 1280 × 704 video with a light-direction ball in the upper-right corner. It edits the scene to match the specified sunlight direction. The scored graph uses the LTX-2.3 22B dev checkpoint, the distilled LoRA at 0.5 and the Relight adapter at 1. It runs eight Euler ancestral CFG++ steps at CFG 1 on one A100 with CPU VAE decoding. [ModelScope adapter](https://modelscope.cn/models/Lightricks/LTX-2.3-22b-IC-LoRA-Relight) · [Publisher's model](https://huggingface.co/Lightricks/LTX-2.3-22b-IC-LoRA-Relight) · [Workflow](workflow.json)

Example input · [room-with-light-ball.mp4](room-with-light-ball.mp4)

```sh
bash tianyi/models/ltx23_relight/run.sh --video /workspace/tianyi/models/ltx23_relight/room-with-light-ball.mp4 --prompt 'relight the video to match the light-direction ball. hard directional sunlight from the right' --output /outputs/relit.mp4
python3 evaluation/davis_relight/evaluate.py --model ltx23_relight
```

The five-clip directional-lighting proxy scored **17.387445 dB** RGB PSNR and **0.652745** SSIM against synthetic targets. [Evaluation](../../../evaluation/davis_relight)
