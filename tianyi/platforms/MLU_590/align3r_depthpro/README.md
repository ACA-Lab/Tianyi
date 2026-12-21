# Align3R Depth Pro on MLU590

[Align3R](https://github.com/jiah-cloud/Align3R) combines two RGB views with depth estimates from [Apple Depth Pro](https://github.com/apple/ml-depth-pro). One MLU590 processes both viewing directions and saves a 224 × 224 point map and confidence map for each image.

## Inference

Put two views of the same scene in `outputs/`. The first run downloads the [Align3R checkpoint](https://huggingface.co/cyun9286/Align3R_DepthPro_ViTLarge_BaseDecoder_512_dpt) and Apple's Depth Pro weights.

```bash
bash tianyi/platforms/MLU_590/align3r_depthpro/run.sh --first /outputs/first.png --second /outputs/second.png --output /outputs/points.npz
```

## 7-Scenes

```bash
python3 evaluation/seven_scenes_valid_depth/evaluate_MLU590.py --model align3r_depthpro
```

The evaluator downloads frames 0 and 10 from Microsoft's Chess sequence 03. It fits each point map to valid Kinect depths and reports the mean symmetric Chamfer distance in metres. The maps and frame scores go to `outputs/align3r_depthpro/seven_scenes_valid_depth/`.
