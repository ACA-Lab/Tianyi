# AnimeSharp 4×

The model uses the Spandrel ESRGAN descriptor in FP32 on one A100. On the 14 Set14 images mean luminance PSNR was **25.828909 dB**. [Model weights](https://huggingface.co/Kim2091/AnimeSharp/tree/7696d95ced82b0c1f2a41f6ac73336133f0a90e1) · [Set14 evaluation](../../../evaluation/set14_sr/README.md)

Example input · [bench-128.png](bench-128.png)

```sh
bash tianyi/models/animesharp_x4/run.sh --image /workspace/tianyi/models/animesharp_x4/bench-128.png --output /outputs/restored.png
python3 evaluation/set14_sr/evaluate.py --model animesharp_x4
```
