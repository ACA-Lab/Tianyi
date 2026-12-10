# FancyVideo I2V

The 61-frame model animates a reference image with the Pixar Renderman SD 1.5 base, CV-VAE and ResAdapter v2. It uses 16 latent frames, motion score 3 and zero-terminal-SNR sampling. [Weights](https://huggingface.co/qihoo360/FancyVideo/tree/4b4b3e8f74e06b2dd815c0b17d87018774d789c8) · [FancyVideo](https://github.com/360CVGroup/FancyVideo/tree/d8bac9dcd3dff1fe8df88bca0ee6181a586df1ce)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/fancyvideo_i2v/run.sh --image /workspace/tianyi/models/fancyvideo_i2v/bear.jpg --prompt 'A bear fishing in a stream' --seed 42 --output /outputs/fancyvideo_i2v/sample.mp4
```

Run `M001618-i2v-08` used one A100 with PyTorch 2.1.2 and CUDA 11.8. All 15 VBench-I2V clips decoded at 768 × 768 and 25 fps. The mean across 10 dimensions was **0.708009635928621**. [Evaluation](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model fancyvideo_i2v
```
