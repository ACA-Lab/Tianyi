# Qwen Lighting Remap on MetaX C500

[Lighting Remap](https://huggingface.co/zooeyy/Qwen-Edit-2511_LightingRemap_Alpha0.2)
uses a colored rectangle to set the direction and color of the light.
The [A100 workflow](../../../models/qwen_lighting_remap/workflow.json)
applies the LoRA at strength 1 to the [2511 Lightning checkpoint](https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning).
The first run downloads the adapter, checkpoint, text encoder and VAE.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated render node. Save your photo
as `outputs/room.jpg`. The rectangle uses inclusive left, top, right and
bottom coordinates in the original image.

```sh
cat > outputs/lighting.jsonl <<'EOF'
{"image":"/outputs/room.jpg","color":"#ffd080","rectangle":[24,24,207,207],"prompt":"Light the room from the top left.","seed":42,"output":"/outputs/relit.png"}
EOF
bash tianyi/platforms/MUXI_C500/qwen_lighting_remap/run.sh --requests /outputs/lighting.jsonl
```

The model removes the rectangle as it edits the image. The workflow uses
scaled FP8 weights, BF16 sampling, four Euler steps, the simple schedule,
CFG 1 and shift 3.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) uses the same 50 color
placements as A100 with CPU seeds 42–91. The judge sees the original photo,
the original instruction and the generated image. Its normalized mean was
**0.692** on C500 and **0.662** on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_lighting_remap
```
