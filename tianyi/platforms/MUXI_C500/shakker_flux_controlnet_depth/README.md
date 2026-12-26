# Shakker FLUX Depth ControlNet on MetaX C500

[Shakker Depth ControlNet](https://huggingface.co/Shakker-Labs/FLUX.1-dev-ControlNet-Depth) uses a depth map to guide image generation. The runner estimates depth from an RGB image with [DPT Hybrid MiDaS](https://huggingface.co/Intel/dpt-hybrid-midas) in FP32, then runs [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) in BF16 with CPU offload.

## Inference

[Build the shared image](../README.md#setup), select the render node for your card. The runner downloads the weights on first use.

Example input · [bench.jpg](../../../models/shakker_flux_controlnet_depth/bench.jpg)

~~~sh
bash tianyi/platforms/MUXI_C500/shakker_flux_controlnet_depth/run.sh \
  --image /workspace/tianyi/models/shakker_flux_controlnet_depth/bench.jpg \
  --prompt 'a photo of a bench' \
  --seed 42 --output /outputs/shakker-depth.png
~~~

The [author's example](https://huggingface.co/Shakker-Labs/FLUX.1-dev-ControlNet-Depth/blob/2fdfbcf28432e544b41151b1064a1666fd0d5b47/README.md) uses 24 steps, guidance 3.5 and control strength 0.5. The runner uses these settings at 512 × 512.

## Evaluation

[GenEval](../../../../evaluation/geneval/MUXI_C500.md#shakker-flux-depth-controlnet-on-c500)
uses the first 100 COCO references and seeds 42–141. Both C500 and A100
estimate depth from each RGB image with eager attention. The C500 runner
saves the resulting maps in `outputs/shakker_flux_controlnet_depth/geneval100_muxic500/depth/`.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shakker_flux_controlnet_depth
~~~
