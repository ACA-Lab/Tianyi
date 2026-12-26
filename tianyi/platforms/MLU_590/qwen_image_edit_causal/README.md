# Qwen Image Edit Causal on MLU590

[LightX2V's block-causal model](https://github.com/ModelTC/Qwen-Image-Edit-Causal)
edits one RGB image in four steps. It uses BF16, true CFG 1.0 and a single
space as the negative prompt. The MLU runs one component at a time. Idle
components stay in host memory.

## Inference

The launcher downloads the [causal checkpoint](https://huggingface.co/lightx2v/Qwen-Image-Edit-Causal)
and the [Qwen Image Edit 2511 tokenizer](https://huggingface.co/Qwen/Qwen-Image-Edit-2511/tree/6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9/tokenizer).

Run from the repository root with the [MLU590 image](../../../../dockerfiles/README.md).

Example input · [castle.jpg](../../../models/qwen_image_edit_causal/castle.jpg)

```bash
bash tianyi/platforms/MLU_590/qwen_image_edit_causal/run.sh \
  --image /workspace/tianyi/models/qwen_image_edit_causal/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) runs 50 edits with seeds
42–91. The judge scores each edit on the MLU using the original image and
instruction.

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_image_edit_causal
```
