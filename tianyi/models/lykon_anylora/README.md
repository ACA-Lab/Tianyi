# AnyLoRA

The A100 run uses the full AnyLoRA Diffusers checkpoint with FP16 denoising and FP32 VAE decoding. It generates 512 × 512 images with PNDM, 50 steps, guidance 7.5 and a CPU noise generator. [Checkpoint](https://huggingface.co/Lykon/AnyLoRA/tree/5dac4354b7f5d32f140e1f0fbc849e92b744f347)

```sh
bash tianyi/models/lykon_anylora/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/lykon_anylora/bench.png
python3 evaluation/geneval/evaluate.py --model lykon_anylora
```

GenEval accepted 78 of 80 single-object images and 9 of 20 two-object images. The category mean was **0.7125**. [Evaluation](../../../evaluation/geneval)
