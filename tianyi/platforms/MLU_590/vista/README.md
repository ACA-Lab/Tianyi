# Vista on MLU590

[Vista](https://github.com/OpenDriveLab/Vista) predicts how a driving scene
will change from a single RGB frame. It downloads the [Vista checkpoint](https://huggingface.co/OpenDriveLab/Vista/tree/a92d28c7b3da931ec959d587153dc45fffe570ef)
and [OpenCLIP encoder](https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K/tree/1c2b8495b28150b8a4922ee1c8edee224c284c0c)
from Hugging Face.

## Inference

The [A100 settings](../../../models/vista/config.json)
use 50 Euler EDM steps and guidance 2.5. Vista runs the denoiser in FP16 and
the VAE in FP32. It saves 25 frames at 768 × 384 and a 10 fps video.

Example input · [road.jpg](../../../models/vista/road.jpg)

```bash
bash tianyi/platforms/MLU_590/vista/run.sh \
  --image /workspace/tianyi/models/vista/road.jpg --seed 42 --output-dir /outputs/vista
```

## Evaluation

This future-frame proxy downloads RGB frames from Virtual KITTI 2 and checks their
hashes against the [15 selected sequences](../../../../evaluation/vkitti2_future/sequences.json).
Each sequence starts with one input frame. The next 24 frames count towards
PSNR and SSIM. The final score averages the 15 sequence means.

```bash
python3 evaluation/vkitti2_future/evaluate_MLU590.py --model vista
```

Results go to `outputs/vista/vkitti2-mlu590/metrics.json`. Use `--score-only`
to score existing predictions.
