# LTX-2.3 CRT Animation on MLU590

The [LTX-2.3 CRT Animation LoRA](https://huggingface.co/lovis93/crt-animation-terminal-ltx-2.3-lora/tree/dae2a78b6bbda5b2bf69191df7093ac2583493c2) gives animations the look of a CRT display. The [A100 workflow](../../../models/ltx23_crt_animation/workflow.json) pairs it at strength 0.7 with the distilled LoRA at 0.5. Both platforms prepend the full archived prefix ``crtanim,` (first token of every prompt).`` to each prompt.

## Inference

Prepare the [shared noise tables](../chronoedit_14b/README.md#inference) once. The first run downloads the [four weights](../../../models/ltx23_crt_animation/config.json) from Hugging Face. The MLU runs the BF16 denoiser for 8 Euler ancestral CFG++ steps at guidance 4, then moves layers to host memory to make room for the audio and video decoders.

```sh
bash tianyi/platforms/MLU_590/ltx23_crt_animation/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx23_crt_animation.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) scores 15 clips on the CPU. Each clip has 33 frames at 576 × 320 and 24 fps. The mean over 16 dimensions was **0.511690** on MLU590 and **0.514528** on A100.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model ltx23_crt_animation
```
