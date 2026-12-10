# 4xRealWebPhoto v4 DAT2

The FP32 opset-17 graph runs on ONNX Runtime 1.19.2 with the CUDA execution provider. Phips publishes the 4× restoration weights under CC BY 4.0. [Checkpoint and model card](https://huggingface.co/Phips/4xRealWebPhoto_v4_dat2/tree/95e9cd50553951c27d86bafbdc1bc27ca8e750d2)

Example input · [bench-128.png](bench-128.png)

```sh
bash tianyi/models/realwebphoto_dat2_x4/run.sh --image /workspace/tianyi/models/realwebphoto_dat2_x4/bench-128.png --output /outputs/upscaled.png
python3 evaluation/div2k_dat/evaluate.py --model realwebphoto_dat2_x4
```

One A100 reconstructed 100 DIV2K validation crops from 64 × 64 bicubic inputs. The original run recorded mean RGB PSNR **25.241282 dB**, mean SSIM **0.715989** and paired KID **0.0008946064**. [Evaluation](../../../evaluation/div2k_dat/README.md)
