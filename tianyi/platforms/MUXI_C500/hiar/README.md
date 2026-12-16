# HiAR on MetaX C500

[HiAR](https://huggingface.co/jackyhate/HiAR/tree/f3f141d74e1a55f3e8c695118bd969b15cedf59a) generates video from text with its EMA checkpoint and [Wan 2.1 components](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B). The timestep-first sampler denoises 21 latent frames in BF16 at timesteps 1000, 750, 500 and 250. C500 uses the low-memory path and sets the prompt seed immediately before drawing the noise. Each clip contains 81 frames at 832 × 480 and 16 fps.

## Inference

Build the shared image from the repository root and set `MUXI_RENDER_DEVICE` to the assigned card's render node. The launcher downloads the weights using the [A100 revisions](../../../models/hiar/config.json).

~~~sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/hiar/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/hiar/swimming.mp4
~~~

## Evaluation

The [VBench evaluator](../../../../evaluation/vbench_t2v/README.md) generates 15 clips using seeds 42 through 56. The CPU judges score the clips across all 16 dimensions.

~~~sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model hiar
~~~
