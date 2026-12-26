# ICEdit Normal LoRA on MLU590

[ICEdit](https://github.com/River-Zhang/ICEdit/blob/74a8f830292b420e96255189a68a183e6b10bcfe/inference.py)
places two copies of the source image side by side. It masks the right half,
applies the edit there and saves that half. The [normal LoRA](https://huggingface.co/RiverZ/normal-lora/tree/8b4a9177f781ead1678b020cbb39f659bb2d2020)
runs with BF16 FLUX.1 Fill on one MLU590.

## Inference

Accept the [FLUX.1 Fill license](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev)
and sign in to Hugging Face before the first download. Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images). The launcher uses the A100 settings of
28 steps and guidance 50. Each component moves to the MLU for its part of the edit.

Example input · [castle.jpg](../../../models/icedit_normal_lora/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/icedit_normal_lora/run.sh \
  --image /workspace/tianyi/models/icedit_normal_lora/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

ImgEdit downloads 50 single-turn instructions and uses CPU seeds 42 through
91. The judge compares the source and the cropped edit against the original
instruction.

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model icedit_normal_lora
```
