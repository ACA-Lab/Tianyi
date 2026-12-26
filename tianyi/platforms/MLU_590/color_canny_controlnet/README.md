# Color-Canny ControlNet on MLU590

[Color-Canny](https://huggingface.co/ghoskno/Color-Canny-Controlnet-model/tree/743370599a342b08747e4ed77285ca03719a95e4) guides Stable Diffusion 1.5 with the colors and edges of an RGB photo. Pass the original photo. The [shared preprocessing](../../../models/color_canny_controlnet/infer.py) resizes it to 512 × 512 and darkens the Canny edges.

## Inference

Run from the repository root with the shared MLU590 image and [A100 math tables](../chronoedit_14b/README.md#inference). The loader fetches SD 1.5 and CLIP from ModelScope, and the ControlNet weights and pipeline configuration from Hugging Face. The [A100 settings](../../../models/color_canny_controlnet/config.json) use 25 UniPC steps, guidance 7 and control strength 0.8 in FP16. ControlNet and the UNet run on MLU590. The CPU solves the 2 × 2 UniPC coefficient systems.

Example input · [bench.jpg](../../../models/color_canny_controlnet/bench.jpg)

```sh
bash tianyi/platforms/MLU_590/color_canny_controlnet/run.sh \
  --image /workspace/tianyi/models/color_canny_controlnet/bench.jpg \
  --prompt 'a photo of a bench' \
  --seed 42 --output /outputs/color_canny_controlnet/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model color_canny_controlnet
```

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts with seeds 42–141 and the same [COCO references](../../../../evaluation/geneval/coco_val2014.jsonl) as A100. Seven prompts use two cropped photos. The CPU detector scored **0.66875** on MLU590 against **0.68750** on A100.
