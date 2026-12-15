# Qwen Edit Anything2Real Alpha on MetaX C500

[Anything2Real Alpha](https://huggingface.co/lrzjason/QwenEdit-Anything2Real_Alpha) edits illustrations and photos with [Qwen Image Edit 2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509). The [A100 loader](../../../models/qwen_edit_anything_to_real/infer.py) maps the adapter keys to the Diffusers format and applies the LoRA at weight 0.8.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500), set
`MUXI_RENDER_DEVICE` to the allocated render node and place a photo in
`outputs/person.jpg`. The first run downloads the base weights and adapter.

```sh
bash tianyi/platforms/MUXI_C500/qwen_edit_anything_to_real/run.sh \
  --image /outputs/person.jpg --prompt 'Turn this illustration into a realistic photograph.' \
  --seed 42 --output /outputs/result.png
```

The model uses a 512 × 512 RGB input, BF16 weights, sequential CPU offload, 30 steps, true CFG 4 and a single space as the negative prompt.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) uses 50 single-turn edits
with CPU seeds 42–91. The Judge receives the original instruction,
source image and generated result. C500 scored 3.48/5 and A100 scored 3.41/5.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_anything_to_real
```
