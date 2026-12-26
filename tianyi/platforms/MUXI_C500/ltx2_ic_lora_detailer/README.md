# LTX-2 IC-LoRA Detailer on MetaX C500

LTX-2 IC-LoRA Detailer animates a reference image and generates a synchronized
audio track. It applies the Detailer adapter to the LTX-2 19B FP8 checkpoint
at strength 1.0 and generates 33 frames at 576 × 320 and 24 fps. The shared
workflow uses 50 Euler steps, CFG 4, BF16 sampling and FP32 CPU VAE decoding.

Select a render node and use the shared C500 image.

Example input · [bear.jpg](../../../models/ltx2_ic_lora_detailer/bear.jpg)

```sh
tianyi/platforms/MUXI_C500/ltx2_ic_lora_detailer/run.sh \
  --image /workspace/tianyi/models/ltx2_ic_lora_detailer/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/ltx2_ic_lora_detailer/sample.mp4
```

The launcher downloads the public weights on first use.
[Detailer adapter](https://huggingface.co/Lightricks/LTX-2-19b-IC-LoRA-Detailer/tree/4c385b23dabce40736f37454ef8887f177ce96b0) · [LTX-2](https://huggingface.co/Lightricks/LTX-2) · [Text encoder](https://huggingface.co/Comfy-Org/ltx-2)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx2_ic_lora_detailer
```

The evaluator downloads the official VBench I2V conditions, generates one
clip for each of the 15 image–prompt pairs, and averages the ten video scores.
[Evaluation setup](../../../../evaluation/vbench_i2v/README.md)
