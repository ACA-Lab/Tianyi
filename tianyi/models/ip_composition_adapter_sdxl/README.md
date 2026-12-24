# IP Composition Adapter for SDXL on A100

The [composition adapter](https://huggingface.co/ostris/ip-composition-adapter)
uses a reference image to guide the layout of an SDXL image. The launcher
downloads SDXL 1.0 from ModelScope and the adapter and
[CLIP-H encoder](https://huggingface.co/h94/IP-Adapter/tree/018e402774aeeddd60609b4ecdb7e298259dc729/models/image_encoder)
from Hugging Face.

## Inference

Save the reference as `outputs/reference.jpg` and run from the repository root.
The FP32 pipeline uses 30 Euler steps at 1152 × 768, guidance 3 and adapter scale 1.

```bash
bash tianyi/models/ip_composition_adapter_sdxl/run.sh --image /outputs/reference.jpg \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts
and seeds 42–141. It downloads the COCO val2014 images listed in the
[reference mapping](../../../evaluation/geneval/coco_val2014_553.jsonl) and applies the recorded crops.

```bash
python3 evaluation/geneval/evaluate.py --model ip_composition_adapter_sdxl
```

Add `--full` to evaluate all 553 prompts.
