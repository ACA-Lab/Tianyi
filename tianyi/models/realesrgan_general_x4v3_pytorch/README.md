# Real-ESRGAN General x4v3 (PyTorch)

This 4× checkpoint uses SRVGGNetCompact with 64 feature channels, PReLU activations and a nearest-neighbor residual. The runner loads the `params` state dictionary and returns an 8-bit RGB image. [Checkpoint](https://huggingface.co/swbsong/RealESRGAN/tree/550638409c7c75a8bdae46303b7798c5a73b8bcd)

Example input · [bench-128.png](bench-128.png)

```sh
bash tianyi/models/realesrgan_general_x4v3_pytorch/run.sh --image /workspace/tianyi/models/realesrgan_general_x4v3_pytorch/bench-128.png --output /outputs/realesrgan.png
python3 evaluation/div2k_center_sr/evaluate.py --model realesrgan_general_x4v3_pytorch
```

Run `M001990-div2k-x4-20261107` reconstructed all 100 DIV2K validation center crops on one A100 in FP32. Mean RGB PSNR was **23.891387 dB**. [Evaluation](../../../evaluation/div2k_center_sr/README.md)
