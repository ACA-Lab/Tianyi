# IP Composition Adapter for SDXL on MLU590

[IP Composition Adapter](https://huggingface.co/ostris/ip-composition-adapter/tree/0d2ed55c441a20c20e09da4dc086097703f26b61) uses the layout of a reference photo to guide SDXL while the prompt sets the subject. The [A100 settings](../../../models/ip_composition_adapter_sdxl/config.json) use FP32, 30 Euler steps, guidance 3 and adapter scale 1. The result is a 1152 × 768 image.

## Inference

The launcher downloads SDXL 1.0 from ModelScope and the adapter and [CLIP-H encoder](https://huggingface.co/h94/IP-Adapter/tree/018e402774aeeddd60609b4ecdb7e298259dc729/models/image_encoder) from Hugging Face.

Example input · [bench.jpg](../../../models/ip_composition_adapter_sdxl/bench.jpg)

```sh
bash tianyi/platforms/MLU_590/ip_composition_adapter_sdxl/run.sh \
  --image /workspace/tianyi/models/ip_composition_adapter_sdxl/bench.jpg \
  --prompt 'a photo of a bench' \
  --seed 42 --output /outputs/bench.png
```

## Evaluation

GenEval fetches the COCO val2014 photos for [100 prompts](../../../../evaluation/geneval/coco_val2014.jsonl). It uses 93 photos directly and builds seven two-object composites. MLU590 generates the images and the CPU scores them. Both platforms scored 77/80 for single objects and 8/20 for two objects, averaging 0.68125.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model ip_composition_adapter_sdxl
```

Add `--full` to evaluate all 553 prompts.
