# HunyuanVideo 1.5 LightX2V Distill (M001124)

Runs the 480p T2V checkpoint in BF16 with four denoising steps and block CPU offload.

```bash
bash tianyi/platforms/MLU_590/hunyuan_video15_lightx2v_distill/run.sh --prompt 'A person swimming in the ocean' --output /outputs/swimming.mp4
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model hunyuan_video15_lightx2v_distill
```

The archived VBench proxy averaged **0.7492343247918478** across 16 dimensions. It uses one 81-frame video per prompt.
