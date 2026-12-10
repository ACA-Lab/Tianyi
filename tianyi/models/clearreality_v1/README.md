# ClearRealityV1

Upscale an RGB image by 4× with the 4x-ClearRealityV1.safetensors checkpoint. Spandrel 0.4.2 loads the network for full-frame FP32 inference. [Model](https://huggingface.co/Kim2091/ClearRealityV1/tree/6bfd32e08342ad5d8ae5ac2fd6629a72d525c76e)

Example input · [portrait.jpg](portrait.jpg)

```sh
bash tianyi/models/clearreality_v1/run.sh --image /workspace/tianyi/models/clearreality_v1/portrait.jpg --output /outputs/upscaled.png
python3 evaluation/commons_portraits/evaluate.py --model clearreality_v1
```

One A100 reconstructed all 96 Commons portraits from 128 × 128 bicubic inputs. Mean RGB PSNR was **28.025316 dB** and mean SSIM was **0.817268**. [Evaluation](../../../evaluation/commons_portraits/README.md)
