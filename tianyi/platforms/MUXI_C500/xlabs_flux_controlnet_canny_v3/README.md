# XLabs FLUX ControlNet Canny v3 on MetaX C500

This ControlNet generates an image from a prompt and the edges of a reference photograph. The launcher downloads the [XLabs Canny weights](https://huggingface.co/XLabs-AI/flux-controlnet-canny-v3/tree/89efcb0f8e15c8d0d0912d93a4ff313e20db5eb6) and FLUX.1-dev base. The A100 and C500 runners use the native Canny thresholds of 100 and 200, BF16 inference, 12 denoising steps, guidance 4 and ControlNet weight 0.8.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE`.

Example input · [bench.jpg](../../../models/xlabs_flux_controlnet_canny_v3/bench.jpg)

~~~bash
tianyi/platforms/MUXI_C500/xlabs_flux_controlnet_canny_v3/run.sh \
  --image /workspace/tianyi/models/xlabs_flux_controlnet_canny_v3/bench.jpg \
  --prompt 'a photo of a bench' \
  --seed 42 --output /outputs/bench.png
~~~

[GenEval](../../../../evaluation/geneval/README.md) uses the same 100 prompts and seeds as A100. It downloads the matched COCO validation photos and builds the seven two-object references from the same crop coordinates.

~~~bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model xlabs_flux_controlnet_canny_v3
~~~
