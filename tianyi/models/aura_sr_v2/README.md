# AuraSR v2

AuraSR tiles an RGB image twice with a half-tile offset and blends the 4× reconstructions. This entry uses the author's `upscale_4x_overlapped` defaults and the v2 float32 checkpoint. The image includes fal's unmodified inference module under CC BY-SA 4.0. [Author code and license](https://github.com/fal-ai/aura-sr/tree/fb48e354c8c3ec4b747c859bc728293aa86b2efa) · [Checkpoint](https://huggingface.co/fal/AuraSR-v2/tree/ff452185a7c8b51206dd62c21c292e7baad5c3a3)

Example input · [bench-128.png](bench-128.png)

```sh
bash tianyi/models/aura_sr_v2/run.sh --image /workspace/tianyi/models/aura_sr_v2/bench-128.png --seed 42 --output /outputs/aura_sr.png
python3 evaluation/portrait_sr/evaluate.py --model aura_sr_v2
```

Run `M000623-portraits-20261107` reconstructed 96 Commons portraits from 128 × 128 inputs on one A100. Mean full-frame RGB PSNR was **28.422449 dB** at 512 × 512. [Evaluation](../../../evaluation/portrait_sr/README.md)
