# PrunaVAED on Ascend 910B

[PrunaVAED](https://huggingface.co/PrunaAI/PrunaVAED) reconstructs nine 448 × 256 frames in BF16 with tiling disabled.

```bash
bash tianyi/platforms/Ascend_910B/prunavaed/run.sh --input /workspace/tianyi/models/prunavaed/road-motion.mp4 --output /outputs/reconstructed.mp4
```

The evaluation downloads [DAVIS 2017](https://davischallenge.org/davis2017/code.html) and measures RGB PSNR on 15 clips before rounding the output pixels.

```bash
python3 evaluation/davis_video_vae/evaluate_ascend910b.py --model prunavaed
```
