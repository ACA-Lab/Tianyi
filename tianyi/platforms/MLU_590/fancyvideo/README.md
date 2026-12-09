# FancyVideo

FancyVideo generates a reference frame from text and animates it with a motion module and a 3D CV-VAE. The launcher downloads the [FancyVideo weights][weights] and [Realistic Vision V5.1 base][base]. Both stages use 25 DDIM steps, guidance 7.5 and the same seed. The 61-frame checkpoint writes 512 × 512 video at 8 fps.

```bash
tianyi/platforms/MLU_590/fancyvideo/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/fancyvideo.mp4
```

The supplementary [VBench evaluation](../../../../evaluation/vbench_t2v/) scores all 61 native frames for each of the 15 prompts on the shared image's CPU scoring route.

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model fancyvideo
```

[weights]: https://huggingface.co/BirdL/FancyVideo/tree/5803b2301e082296b71191a6165bbb67d9b0b42b
[base]: https://huggingface.co/SG161222/Realistic_Vision_V5.1_noVAE/tree/1e9f017a7b1eaefb63a1900ea6c5953d2739fd21
