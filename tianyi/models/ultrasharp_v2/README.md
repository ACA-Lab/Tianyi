# UltraSharpV2

Upscale an RGB image by 4× with the 4x-UltraSharpV2.safetensors checkpoint. Spandrel 0.4.2 loads the network for full-frame FP32 inference. [Model](https://huggingface.co/Kim2091/UltraSharpV2/tree/2d1db39ff692c111da92112d49f833e4ad7035ae)

Example input · [portrait.jpg](portrait.jpg)

```sh
bash tianyi/models/ultrasharp_v2/run.sh --image /workspace/tianyi/models/ultrasharp_v2/portrait.jpg --output /outputs/upscaled.png
python3 evaluation/commons_portraits/evaluate.py --model ultrasharp_v2
```

One A100 reconstructed all 96 Commons portraits from 128 × 128 bicubic inputs. Mean RGB PSNR was **30.261275 dB** and mean SSIM was **0.860426**. [Evaluation](../../../evaluation/commons_portraits/README.md)
