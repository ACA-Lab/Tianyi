# Qwen Edit 2509 Next Scene on MetaX C500

Next Scene is a Qwen Image Edit 2509 adapter for generating a new shot from an input image and a text instruction. The launcher fits the source within 768 × 768 and generates a 768 × 768 image in 20 steps. It downloads the pinned base model and adapter from Hugging Face. [Base model](https://huggingface.co/Qwen/Qwen-Image-Edit-2509/tree/d3968ef930e841f4c73640fb8afa3b306a78167e) · [Next Scene adapter](https://huggingface.co/lovis93/next-scene-qwen-image-lora-2509/tree/9b9da698b8a5370efd875f18b1727cc1119f3863)

## Inference

Build the shared image using the [C500 setup](../whitebox_cartoonizer/README.md). Put `input.jpg` in your input directory.

```sh
export MUXI_RENDER_DEVICE=/dev/dri/renderD128  # Use your card's render node.
TIANYI_ASSET_DIR=/path/to/inputs bash tianyi/platforms/MUXI_C500/qwen_edit_next_scene/run.sh \
  --image /assets/input.jpg --prompt "Show the same scene from a lower camera angle" \
  --seed 42 --output /outputs/next_scene.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model qwen_edit_next_scene
```

The accepted C500 run scored **0.726** on the [50-image ImgEdit benchmark](../../../../evaluation/imgedit/README.md).
