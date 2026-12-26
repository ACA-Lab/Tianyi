# Qualcomm Real-ESRGAN x4plus on MLU590

Real-ESRGAN x4plus reconstructs 512 × 512 RGB patches from 128 × 128 inputs. The runner downloads the [Qualcomm v0.60.0 FP32 export](https://huggingface.co/qualcomm/Real-ESRGAN-x4plus/tree/29a1717efe49ef863f9e527116ed3f4c2fa32943) and executes its ONNX operators on MLU590.

Example input · [bench-128.png](../../../models/qai_realesrgan_x4plus/bench-128.png)

```sh
bash tianyi/platforms/MLU_590/qai_realesrgan_x4plus/run.sh \
  --image /workspace/tianyi/models/qai_realesrgan_x4plus/bench-128.png \
  --output /outputs/upscaled.png
```

```sh
python3 evaluation/div2k_grid_sr/evaluate_MLU590.py --model qai_realesrgan_x4plus
```

The evaluator reports RGB PSNR and SSIM on the same [900 DIV2K validation patches](../../../../evaluation/div2k_grid_sr/README.md) as A100.
