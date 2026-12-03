# SD3.5 Large Photorealistic LoRA

The A100 run attached the Photorealistic adapter to Stable Diffusion 3.5 Large. The FP16 pipeline runs on one A100 and uses 1024 × 1024 images, 28 FlowMatch Euler steps with shift 3, guidance 4.5 and a CPU noise generator. [Adapter](https://huggingface.co/prithivMLmods/SD3.5-Large-Photorealistic-LoRA/tree/cc0210577df3904ec259d757cfd4ac2a8b158311) · [Base checkpoint](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-3.5-large)

```sh
bash tianyi/models/sd35_large_photorealistic_lora/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sd35_large_photorealistic_lora/bench.png
python3 evaluation/geneval/evaluate.py --model sd35_large_photorealistic_lora
```

GenEval accepted 80 of 80 single-object images and 16 of 20 two-object images. The category mean was **0.9**. [Evaluation](../../../evaluation/geneval)
