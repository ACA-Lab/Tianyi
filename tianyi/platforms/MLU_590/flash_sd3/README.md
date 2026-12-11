# Flash SD3 on MLU590

Flash SD3 applies Jasper's [four-step adapter](https://huggingface.co/jasperai/flash-sd3/tree/fb184d916f9193a81a4264758eb0ebbff1c56b69) to [SD3 Medium](https://modelscope.cn/models/stabilityai/stable-diffusion-3-medium-diffusers). The launcher downloads both pinned checkpoints. It uses two CLIP encoders and the publisher's Flash Euler scheduler to generate 1024 × 1024 images at guidance 0.

```sh
tianyi/platforms/MLU_590/flash_sd3/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model flash_sd3
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts and scores the generated images on CPU. With TF32 matmul disabled and convolution TF32 enabled, both archived runs scored 0.85.
