# AnimateDiff Motion Adapter v1.4 on MetaX C500

AnimateDiff adds motion to a Stable Diffusion image model to generate short clips
from a text prompt. This launcher uses Realistic Vision V5.1 with the v1.4 motion
adapter and SD VAE FT-EMA. It uses the same FP32 weights, 25 DDIM steps, guidance
7.5, and CPU seed generator as A100. [Motion adapter](https://huggingface.co/guoyww/animatediff-motion-adapter-v1-4/tree/f9c0aa6ac321d5b9de5ade83d37b58550ae197cf)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render
node. The launcher downloads the weights on first use and writes a 512 × 512
MP4 at 10 fps.

```sh
bash tianyi/platforms/MUXI_C500/animatediff_motion_v14/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimming.mp4
```

VBench evaluates 15 prompts with seeds 42–56 and reports the mean of 16
dimensions. The C500 acceptance score was **0.645329**.
[VBench protocol](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model animatediff_motion_v14
```
