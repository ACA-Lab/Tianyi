# Swin2SR Classical 2×

Restore a low-resolution RGB image at the checkpoint’s native scale with the Transformers Swin2SR processor. The scored run used FP32 on one A100. [Model checkpoint](https://huggingface.co/caidas/swin2SR-classical-sr-x2-64/tree/cee1c923c6a37361c6e5650b65dcf4be821e5d52)

Example input · [bench-128.png](bench-128.png)

```sh
bash tianyi/models/swin2sr_classical_x2/run.sh --image /workspace/tianyi/models/swin2sr_classical_x2/bench-128.png --output /outputs/restored.png
python3 evaluation/div2k_sr/evaluate.py --model swin2sr_classical_x2
```

Using a 2× Pillow bicubic reduction of each validation image, the model achieved **35.352817 dB** mean RGB PSNR and **0.943050** mean RGB SSIM over 100 images. [DIV2K evaluation](../../../evaluation/div2k_sr/README.md)
