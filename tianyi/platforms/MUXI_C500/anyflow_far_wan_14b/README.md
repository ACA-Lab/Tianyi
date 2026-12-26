# AnyFlow FAR Wan 14B on MetaX C500

AnyFlow FAR generates video from a text prompt in four steps. The preset produces 81 frames at 832 × 480 and 16 fps with guidance 1. The pipeline uses BF16 for sampling and retains the transformer layers marked for FP32. It uses sequential CPU offload, tiled VAE decoding and the author’s FlowMap scheduler. [Checkpoint](https://huggingface.co/nvidia/AnyFlow-FAR-Wan2.1-14B-Diffusers/tree/6207c4512a306d2a5a564df66b04a78668923740)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE`. The launcher downloads the model on first use.

~~~sh
tianyi/platforms/MUXI_C500/anyflow_far_wan_14b/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimming.mp4
~~~

The [VBench evaluation](../../../../evaluation/vbench_t2v/README.md) generates one clip per frozen prompt and scores 16 dimensions.

~~~sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model anyflow_far_wan_14b
~~~
