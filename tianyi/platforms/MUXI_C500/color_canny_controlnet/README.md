# Color-Canny ControlNet on MetaX C500

[Color-Canny ControlNet](https://huggingface.co/ghoskno/Color-Canny-Controlnet-model)
guides Stable Diffusion 1.5 with the colors and edges of a reference image.
The runner resizes the photo to 512 × 512 and darkens its Canny edges.

## Inference

Follow the [C500 setup](../README.md#setup) and prepare the shared
[A100 noise table](../pyramid_flow_sd3/README.md#inference) in `outputs/`.
The first run downloads ControlNet and the pipeline configuration from
Hugging Face and the SD 1.5 and CLIP weights from ModelScope.

Save the [COCO bench photo](https://s3.amazonaws.com/images.cocodataset.org/val2014/COCO_val2014_000000388290.jpg)
as `outputs/bench.jpg`. The FP16 pipeline uses 25 UniPC steps, guidance 7
and ControlNet strength 0.8.

```sh
bash tianyi/platforms/MUXI_C500/color_canny_controlnet/run.sh \
  --image /outputs/bench.jpg --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/result.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/MUXI_C500.md#color-canny-controlnet-on-metax-c500)
pairs the first 100 prompts with COCO val2014 references and uses seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model color_canny_controlnet
```
