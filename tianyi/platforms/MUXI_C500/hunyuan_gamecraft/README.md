# Hunyuan-GameCraft on MetaX C500

[Hunyuan-GameCraft](https://huggingface.co/tencent/Hunyuan-GameCraft-1.0)
animates a scene from a starting image, a text description and a camera action.
The [A100 sampler](../../../models/hunyuan_gamecraft/infer.py) produces 33 frames
at 1216 × 704 and 24 fps with six steps, guidance 2 and flow shift 5.
The launcher enables MACA’s A100-compatible random number generator for inference.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to your assigned render node. The first run downloads the
weights from Hugging Face.

Example input · [start.jpg](../../../models/hunyuan_gamecraft/start.jpg)

```sh
bash tianyi/platforms/MUXI_C500/hunyuan_gamecraft/run.sh \
  --image /workspace/tianyi/models/hunyuan_gamecraft/start.jpg \
  --prompt 'A kitchen interior' \
  --action left --seed 42 --output /outputs/gallery.mp4
```

Use `W`, `S`, `A` or `D` to move and `left`, `right`, `up` or `down` to turn.

## Evaluation

[WBench](../../../../evaluation/wbench_navigation/README.md) measures navigation
accuracy for the first action in each of 15 scenes.

```sh
python3 -m evaluation.wbench_navigation.evaluate_MUXIC500
```
