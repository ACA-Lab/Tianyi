# LongVie2 on MLU590

[LongVie2](https://github.com/Vchitect/LongVie) animates a starting image using depth and point tracks. Depth describes the scene geometry and the tracks guide how the objects move. This example outputs 81 frames at 640 × 352 and 16 fps.

## Inference

Save a request as `outputs/requests.json` and put the image and two matching 81-frame clips in `outputs/`. The container sees this directory as `/outputs`.

```json
[
  {
    "prompt": "A colored sphere rolls across a gray floor.",
    "image": "/outputs/first.png",
    "depth": "/outputs/depth.mp4",
    "track": "/outputs/track.mp4",
    "seed": 42,
    "output": "/outputs/result.mp4"
  }
]
```

```sh
bash tianyi/platforms/MLU_590/longvie2/run.sh --requests /outputs/requests.json
```

The first run downloads [LongVie2](https://huggingface.co/Vchitect/LongVie2) and [Wan2.1 I2V 14B](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P). The example uses 50 steps. The MLU runs the BF16 model, with double-precision position calculations on the CPU.

## Evaluation

```sh
python3 evaluation/movi_longvie2/evaluate_MLU590.py --model longvie2
```

The benchmark reconstructs 15 [MOVi-A](https://huggingface.co/datasets/frankzydou/RigidFormer-MOVi) test scenes at 20 steps and guidance 5. It averages RGB SSIM and PSNR over 81 frames per scene, then across scenes. This is a paired reconstruction test. Each source clip supplies its own first frame, depth and tracks.

For the same controls used on A100, copy `inputs/` and `requests.json` from that run into `outputs/longvie2/movi_a_mlu590/` and add `--reuse-inputs`. With those inputs, mean SSIM was 0.921811 on MLU590 and 0.920137 on A100.
