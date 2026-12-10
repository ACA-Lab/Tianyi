# UltraSharp

Upscale an RGB image by 4× with the 4x-UltraSharp.safetensors checkpoint. Spandrel 0.4.2 loads the network for full-frame FP32 inference. [Model](https://huggingface.co/Kim2091/UltraSharp/tree/920fe218c211f831b43cb30327f203e2b59f5dab)

Example input · [portrait.jpg](portrait.jpg)

```sh
bash tianyi/models/ultrasharp/run.sh --image /workspace/tianyi/models/ultrasharp/portrait.jpg --output /outputs/upscaled.png
python3 evaluation/commons_portraits/evaluate.py --model ultrasharp
```

One A100 reconstructed all 96 Commons portraits from 128 × 128 bicubic inputs. Mean RGB PSNR was **27.224737 dB** and mean SSIM was **0.791020**. [Evaluation](../../../evaluation/commons_portraits/README.md)
