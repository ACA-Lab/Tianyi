# AnimateDiff Motion LoRA v1.5.3 on MetaX C500

AnimateDiff adds motion to a Stable Diffusion model so it can generate short videos from text. This configuration uses Realistic Vision V5.1, the v1.5.3 MotionAdapter and the published Motion LoRA at strength 1. C500 and A100 run in float32 with 25 DDIM steps, guidance 7.5 and a CPU generator. [AnimateDiff Motion LoRA](https://huggingface.co/guoyww/animatediff-motion-lora-v1-5-3)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads the model weights from Hugging Face.

```bash
bash tianyi/platforms/MUXI_C500/animatediff_lora_v1_5_3/run.sh \
    --prompt "a person swimming in ocean" --seed 42 --output /outputs/sample.mp4
```

The video contains 16 frames at 512 × 512 and 6.25 fps. Run the [VBench evaluation](../../../../evaluation/vbench_t2v/README.md) on the 15 frozen prompts.

```bash
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model animatediff_lora_v1_5_3
```
