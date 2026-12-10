# Swin2SR Realworld 4× BSRGAN-PSNR

Restore a low-resolution RGB image at the checkpoint’s native scale with the Transformers Swin2SR processor. The scored run used FP32 on one A100. [Model checkpoint](https://huggingface.co/caidas/swin2SR-realworld-sr-x4-64-bsrgan-psnr/tree/bb13f02e45e88d00b6c202b3fbe6a181af144606)

Example input · [bench-128.png](bench-128.png)

```sh
bash tianyi/models/swin2sr_realworld_x4/run.sh --image /workspace/tianyi/models/swin2sr_realworld_x4/bench-128.png --output /outputs/restored.png
python3 evaluation/div2k_sr/evaluate.py --model swin2sr_realworld_x4
```

Using the released Track 1 bicubic 4× inputs, the model achieved **27.026785 dB** mean RGB PSNR and **0.774626** mean RGB SSIM over 100 images. [DIV2K evaluation](../../../evaluation/div2k_sr/README.md)
