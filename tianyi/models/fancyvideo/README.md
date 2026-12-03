# FancyVideo

FancyVideo first generates a reference image, then animates it with its motion module and 3D CV-VAE. This A100 run used the 61-frame checkpoint, Realistic Vision V5.1 Diffusers components and the v2 SD1.5 resolution adapter. Both stages use 25 DDIM steps, guidance 7.5 and the same seed. [FancyVideo weights](https://huggingface.co/BirdL/FancyVideo/tree/5803b2301e082296b71191a6165bbb67d9b0b42b) · [Realistic Vision base](https://huggingface.co/SG161222/Realistic_Vision_V5.1_noVAE/tree/1e9f017a7b1eaefb63a1900ea6c5953d2739fd21) · [Author’s implementation](https://github.com/360CVGroup/FancyVideo/tree/d8bac9dcd3dff1fe8df88bca0ee6181a586df1ce)

```sh
bash tianyi/models/fancyvideo/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/fancyvideo/swimming.mp4
```

The model received `video_length=16` and produced 61 decoded frames per video at 512 × 512 and 8 fps. The supplementary evaluation scores all 61 frames in each of 15 clips, using the frozen prompts, seeds 42–56 and all 16 VBench dimensions. The recorded macro mean was **0.6709437458948436**. The standard contract for this model calls for 16 decoded frames. [Generation parameters](config.json) · [VBench prompt set](../../../evaluation/vbench_t2v/fixtures.json)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model fancyvideo
```
