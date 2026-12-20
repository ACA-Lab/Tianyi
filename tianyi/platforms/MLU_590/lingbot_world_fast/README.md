# LingBot World Fast on MLU590

[LingBot World Fast](https://github.com/Robbyant/lingbot-world) animates an image from a text prompt. The runner downloads the [Fast transformer](https://huggingface.co/robbyant/lingbot-world-fast) and the [Base Cam](https://huggingface.co/robbyant/lingbot-world-base-cam) text encoder, tokenizer and VAE from Hugging Face. Both platforms use four denoising steps per chunk, with no camera trajectory.

## Inference

Four MLU590 cards share the BF16 transformer through FSDP and Ulysses sequence parallelism. T5 runs on CPU. The FP32 VAE decodes 81 frames at 16 fps. The input aspect ratio determines the dimensions within the 480 × 832 pixel budget.

If the shared Hugging Face cache lacks the [noise tables](../../../../scripts/build_mlu590_sincos.py), run `python3 -m scripts.build_mlu590_sincos` once on A100 and copy `$HF_HOME/tianyi/a100-sincos` to the MLU cache.

```sh
MLU_CARDS=0,1,2,3 bash tianyi/platforms/MLU_590/lingbot_world_fast/run.sh \
    --image /outputs/source.jpg --prompt "Ripples spread across a lake" \
    --seed 42 --output /outputs/lingbot-fast.mp4
```

## VBench I2V

The [evaluation](../../../../evaluation/vbench_i2v) generates 15 clips with seeds 42–56 from the same image and prompt pairs as A100. The mean over ten dimensions was **0.795359** on MLU590 and **0.773878** on A100.

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model lingbot_world_fast
```
