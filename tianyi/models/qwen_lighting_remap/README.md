# zooeyy Qwen-Edit-2511_LightingRemap_Alpha0.2

The loader paints the reviewed solid color and rectangle onto each original source image. The 50 frozen placements are keyed by source RGB pixels in `placements.json`. The staged reference is scaled to one megapixel using Lanczos. The 2511 Lightning base loads the lighting adapter at strength 1, with four Euler steps, CFG 1 and AuraFlow shift 3. The model receives its recorded Chinese color-block removal instruction before the original edit instruction. The Judge receives the untouched source and the original instruction. [Model](https://huggingface.co/zooeyy/Qwen-Edit-2511_LightingRemap_Alpha0.2/tree/5388003a641e81e04956cfd429b6bcaad9741922) · [Text encoder](https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/tree/1f12b17be14c89b026c51a91d67c32f84bb047bc) · [VAE](https://huggingface.co/Comfy-Org/Qwen-Image/tree/1f12b17be14c89b026c51a91d67c32f84bb047bc)

Example inputs · [kitchen-00.jpg](kitchen-00.jpg) · [sample-request.jsonl](sample-request.jsonl)

```sh
bash tianyi/models/qwen_lighting_remap/run.sh \
  --requests /workspace/tianyi/models/qwen_lighting_remap/sample-request.jsonl
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model qwen_lighting_remap
```

For a new source image, provide `color` (for example, `"#00ff00"`) and `rectangle` (inclusive left, top, right and bottom coordinates) in the JSONL request.

Run `M002345-edit-07` scored 50 edits on one A100. The ImgEdit Judge mean was **3.31/5 (0.662)**. The 13 responses that violated the rubric’s ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
