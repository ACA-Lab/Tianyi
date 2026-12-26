# DreamOmni2 on MLU590

[DreamOmni2](https://github.com/dvlab-research/DreamOmni2/tree/b0b98e03bfc95c2bf0f27a5f9ca33d9b16a525b5)
uses Qwen2.5-VL to rewrite the edit instruction, then applies the
[editing LoRA](https://huggingface.co/xiabs/DreamOmni2) to FLUX.1 Kontext.
Both stages run on one MLU590. The language model moves to host memory
before the 30 BF16 denoising steps with guidance 3.5.

## Inference

Accept the [Kontext license](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev)
and set `HF_TOKEN` for the first download. Build the
[shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images)
and place a photo in `outputs/`.

```sh
bash tianyi/platforms/MLU_590/dreamomni2/run.sh \
    --image /outputs/source.jpg --prompt 'Change the jacket to green.' \
    --seed 42 --output /outputs/edited.png
```

## Evaluation

ImgEdit downloads 50 single-turn edits and runs them with device seeds
42 through 91. The judge compares each source and edited image against
the original instruction.

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model dreamomni2
```
