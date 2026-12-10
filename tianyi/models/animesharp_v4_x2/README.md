# AnimeSharp V4 2×

The ComfyUI upscale node uses 512-pixel tiles with a 32-pixel overlap. All 14 validation inputs fit in one tile. On the 14 Set14 images mean luminance PSNR was **31.321564 dB**. [Model weights](https://huggingface.co/Kim2091/2x-AnimeSharpV4/tree/1a9339b5c308ab3990f6233be2c1169a75772878) · [Set14 evaluation](../../../evaluation/set14_sr/README.md)

Example input · [bench-128.png](bench-128.png)

```sh
bash tianyi/models/animesharp_v4_x2/run.sh --image /workspace/tianyi/models/animesharp_v4_x2/bench-128.png --output /outputs/restored.png
python3 evaluation/set14_sr/evaluate.py --model animesharp_v4_x2
```
