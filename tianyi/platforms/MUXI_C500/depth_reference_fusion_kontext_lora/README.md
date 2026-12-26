# Depth Reference Fusion Kontext LoRA on MetaX C500

This adapter guides FLUX.1 Kontext with a depth map while preserving details of the reference subject. The C500 uses the [A100 pipeline](../../../models/depth_reference_fusion_kontext_lora/infer.py) with BF16 weights, model CPU offload and tiled VAE decoding.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to your allocated render node. The first run downloads [FLUX.1 Kontext](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev) from ModelScope and the [adapter](https://huggingface.co/thedeoxen/FLUX.1-Kontext-dev-reference-depth-fusion-LORA) from Hugging Face.

For the author's workflow, place the reference photo on the left and the depth map on the right of a single image.

Example input · [castle.jpg](../../../models/depth_reference_fusion_kontext_lora/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/depth_reference_fusion_kontext_lora/run.sh \
  --image /workspace/tianyi/models/depth_reference_fusion_kontext_lora/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/result.png
```

## Evaluation

The [ImgEdit benchmark](../../../../evaluation/imgedit/README.md) uses the original image and instruction for each of the 50 edits on both platforms. Sampling uses 28 FlowMatch Euler steps, guidance 2.5 and automatic resizing up to 1,048,576 pixels.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model depth_reference_fusion_kontext_lora
```
