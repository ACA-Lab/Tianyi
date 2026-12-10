# Swin2SR Lightweight 2×

Restore a low-resolution RGB image at the checkpoint’s native scale with the Transformers Swin2SR processor. The scored run used FP32 on one A100. [Model checkpoint](https://huggingface.co/caidas/swin2SR-lightweight-x2-64/tree/07e8e61492ce6daf4f34c651622960faf110c17f)

Example input · [bench-128.png](bench-128.png)

```sh
bash tianyi/models/swin2sr_lightweight_x2/run.sh --image /workspace/tianyi/models/swin2sr_lightweight_x2/bench-128.png --output /outputs/restored.png
python3 evaluation/div2k_sr/evaluate.py --model swin2sr_lightweight_x2
```

Using a 2× Pillow bicubic reduction of each validation image, the model achieved **34.984800 dB** mean RGB PSNR and **0.940159** mean RGB SSIM over 100 images. [DIV2K evaluation](../../../evaluation/div2k_sr/README.md)
