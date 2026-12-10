# IP Composition Adapter for SDXL

Generate a 1152 × 768 image from a prompt and a composition reference on one A100. The FP32 pipeline uses SDXL 1.0, CLIP-H, adapter scale 1.0, 30 Euler steps and guidance 3. [Adapter](https://huggingface.co/ostris/ip-composition-adapter/tree/0d2ed55c441a20c20e09da4dc086097703f26b61) · [CLIP-H](https://huggingface.co/h94/IP-Adapter/tree/018e402774aeeddd60609b4ecdb7e298259dc729/models/image_encoder)

Example input · [bench.jpg](bench.jpg)

```sh
tianyi/models/ip_composition_adapter_sdxl/run.sh --image /workspace/tianyi/models/ip_composition_adapter_sdxl/bench.jpg \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

GenEval100 uses 93 COCO val2014 photos and seven two-object composites as references. The archived run accepted 77/80 single-object images and 8/20 two-object images for a mean category accuracy of **0.68125**. [Reference mapping](../../../evaluation/geneval/coco_val2014.jsonl) · [Evaluation](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model ip_composition_adapter_sdxl
```
