# LongVie2 on MLU590

[LongVie2](https://github.com/Vchitect/LongVie) animates a starting image using depth and point tracks. Depth describes the scene geometry and the tracks guide how the objects move. This example outputs 81 frames at 640 × 352 and 16 fps.

## Inference

Example inputs · [sample-motion.json](../../../models/longvie2/sample-motion.json) · [sphere-start.png](../../../models/longvie2/sphere-start.png) · [sphere-depth.mp4](../../../models/longvie2/sphere-depth.mp4) · [sphere-tracks.mp4](../../../models/longvie2/sphere-tracks.mp4)

```sh
bash tianyi/platforms/MLU_590/longvie2/run.sh \
  --requests /workspace/tianyi/models/longvie2/sample-motion.json
```

The first run downloads [LongVie2](https://huggingface.co/Vchitect/LongVie2) and [Wan2.1 I2V 14B](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P). The example uses 50 steps. The MLU runs the BF16 model, with double-precision position calculations on the CPU.

## Evaluation

```sh
python3 evaluation/movi_longvie2/evaluate_MLU590.py --model longvie2
```

The benchmark reconstructs 15 [MOVi-A](https://huggingface.co/datasets/frankzydou/RigidFormer-MOVi) test scenes at 20 steps and guidance 5. It averages RGB SSIM and PSNR over 81 frames per scene, then across scenes. This is a paired reconstruction test. Each source clip supplies its own first frame, depth and tracks.

For the same controls used on A100, copy `inputs/` and `requests.json` from that run into `outputs/longvie2/movi_a_mlu590/` and add `--reuse-inputs`. With those inputs, mean SSIM was 0.921811 on MLU590 and 0.920137 on A100.
