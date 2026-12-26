# DreamOmni2 7.6B GGUF on MLU590

[DreamOmni2](https://github.com/dvlab-research/DreamOmni2/tree/b0b98e03bfc95c2bf0f27a5f9ca33d9b16a525b5) edits a photo from a text instruction. The F16 vision-language model reads the image and rewrites the instruction for the BF16 Kontext editor. Both run on one MLU590. The editor uses the [A100 settings](../../../models/dreamomni2_gguf/config.json) with LoRA weight 1, 30 steps and guidance 3.5.

## Inference

Prepare the [shared noise tables](../chronoedit_14b/README.md#inference) once. The first run downloads the [GGUF model, projector and LoRA](https://huggingface.co/rafacost/DreamOmni2-7.6B-GGUF/tree/4e2a53811edad29226f307572e2bcf0b497c1625) and the [Kontext weights](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/tree/5c690de7673c75afa6fa81d0f5f198216f088d33).

Example input · [input.png](../../../models/dreamomni2_gguf/input.png)

```sh
bash tianyi/platforms/MLU_590/dreamomni2_gguf/run.sh \
  --image /workspace/tianyi/models/dreamomni2_gguf/input.png \
  --prompt 'Change the mug to light blue' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) uses 50 image and instruction pairs with seeds 42–91. Each edit starts with a fresh instruction from the vision-language model. The normalized score was **0.694** on MLU590 and **0.68** on A100.

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model dreamomni2_gguf
```
