# PromeAI FLUX Lineart ControlNet on MetaX C500

PromeAI Lineart uses a caption and a white-on-black line drawing to guide
FLUX.1-dev. The runner downloads the [ControlNet](https://huggingface.co/promeai/FLUX.1-controlnet-lineart-promeai/tree/912c5b6543db8dcf30c4e2426a5ebdc37fadb771)
and [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
on first use. Both platforms use BF16, model CPU offload, 28 steps,
guidance 3.5 and ControlNet scale 0.6.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE`. The output
keeps the input width and height.

Example input · [lineart.png](../../../models/promeai_flux_lineart_controlnet/lineart.png)

```sh
bash tianyi/platforms/MUXI_C500/promeai_flux_lineart_controlnet/run.sh \
  --image /workspace/tianyi/models/promeai_flux_lineart_controlnet/lineart.png \
  --prompt 'A wooden bench in a park' \
  --seed 44 --output /outputs/bicycle.png
```

## Evaluation

Use the [COCO and PiDiNet guide](../../../../evaluation/coco_pidinet_lineart/README.md)
to share the same 100 line maps and captions with the A100 run. The evaluator
compares the generated edges with the input lines within eight pixels.

```sh
python3 -m evaluation.coco_pidinet_lineart.evaluate_MUXIC500 \
  --model promeai_flux_lineart_controlnet --reuse-conditions
```
