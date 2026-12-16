# Shakker FLUX Depth ControlNet on MetaX C500

[Shakker Depth ControlNet](https://huggingface.co/Shakker-Labs/FLUX.1-dev-ControlNet-Depth) uses a depth map to guide image generation. The runner estimates depth from an RGB image with [DPT Hybrid MiDaS](https://huggingface.co/Intel/dpt-hybrid-midas) in FP32, then runs [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) in BF16 with CPU offload.

## Inference

Build the shared image, select the render node for your card and place an RGB image in `outputs/reference.jpg`. The runner downloads the weights on first use.

~~~sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/shakker_flux_controlnet_depth/run.sh \
  --image /outputs/reference.jpg --prompt "a photo of a bench" \
  --seed 42 --output /outputs/shakker-depth.png
~~~

The [author's example](https://huggingface.co/Shakker-Labs/FLUX.1-dev-ControlNet-Depth/blob/2fdfbcf28432e544b41151b1064a1666fd0d5b47/README.md) uses 24 steps, guidance 3.5 and control strength 0.5. The paired A100 and C500 runs used these settings at 512 × 512. The A100 launcher still defaults to 20 steps.

## Evaluation

The [GenEval evaluation](../../../../evaluation/geneval/) prepares 100 COCO references and scores single-object and two-object prompts. The paired 24-step comparison used the same precomputed DPT maps on both cards. This command reconstructs the maps from the reference images.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shakker_flux_controlnet_depth
~~~
