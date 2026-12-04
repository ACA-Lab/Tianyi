# Open-Sora v2

The 256p pipeline generates a reference image with FLUX and animates it with Open-Sora. The verified run used one 40 GB A100, CPU T5 and alternating image/video model offload. It produced 129 frames at 336 × 192 and 24 fps.

```bash
bash tianyi/models/opensora_v2/run.sh --prompt "Rain falling gently on the ocean" \
    --output /outputs/opensora-v2.mp4
python3 -m evaluation.vbench_t2v.evaluate --model opensora_v2
```

The 15-prompt VBench run scored **0.719022** across 16 dimensions. [Author code](https://github.com/hpcaitech/Open-Sora/tree/7ad6a96a135feb81f755c84fb391818718f6beb2) · [Publisher weights](https://huggingface.co/hpcai-tech/Open-Sora-v2/tree/5dd4b85059c49be387828d833060d80036cb160d)
