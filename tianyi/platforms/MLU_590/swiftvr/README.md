# SwiftVR on MLU590

[SwiftVR](https://github.com/H-oliday/SwiftVR/tree/dbec2f993ab5b0abf9a2ae2eae67117d5cadb8a7) restores low-resolution video at 4× scale. It processes clips of 24 frames with BF16 weights and PyTorch SDPA. The MLU runner uses the author's blocking transfers and keeps TF32 enabled for matrix multiplication and convolution.

## Inference

The first run downloads the [checkpoint](https://huggingface.co/H-oliday/SwiftVR/tree/743ed2530c550764905400f38eb6cc41af5abc80). Place a video or a folder of numbered frames under `outputs/`.

```bash
bash tianyi/platforms/MLU_590/swiftvr/run.sh --input /outputs/clip.mp4 --output /outputs/restored.mp4
```

## Evaluation

The [REDS validation split](https://huggingface.co/datasets/snah/REDS/tree/62dc25d16e6f43d2214f1b365023abda86f7a0ae) has 30 sequences. SwiftVR emits 97 frames from each 100-frame input. The scorer compares each output with the top-left 1280 × 704 region of the reference frame and averages by sequence.

```bash
python3 evaluation/reds_swiftvr/evaluate_MLU590.py --model swiftvr
```

MLU590 scored 22.22915 dB PSNR and 0.581941 SSIM. A100 scored 22.22381 dB and 0.581904.
