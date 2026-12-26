# Krea 2 ReID on MetaX C500

[Krea 2 ReID](https://huggingface.co/yijunwang2/krea2-reid) keeps a person's
identity while changing the scene or clothing. It combines
[Krea 2 Turbo](https://huggingface.co/krea/Krea-2-Turbo/tree/98e0fe118d17c9e3547fbb2e25acdbae2cadf7c7) with a rank-32 LoRA
and the [Qwen3-VL processor](https://modelscope.cn/models/Qwen/Qwen3-VL-4B-Instruct/files?Revision=0196dc7bb23f3c742616147c3254d0e4f1207787).

## Inference

Follow the [C500 setup](../README.md#setup). Accept the Krea 2 Turbo terms on Hugging Face and set
`HF_TOKEN` to a read token for that account. The launcher downloads the
base model and LoRA from Hugging Face and the processor from ModelScope.

Example input · [portrait.jpg](../../../models/krea2_reid/portrait.jpg)

```sh
bash tianyi/platforms/MUXI_C500/krea2_reid/run.sh \
  --image /workspace/tianyi/models/krea2_reid/portrait.jpg \
  --prompt 'Give the subject a blue jacket.' \
  --seed 42 --output /outputs/result.png
```

The [A100 configuration](../../../models/krea2_reid/config.json) sets
512 × 512 output, eight steps and guidance 0. Both platforms use BF16,
adapter weight 1 and a CPU generator. The reference image is encoded in
the prompt with a 147,456-pixel limit for both image paths.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) scores 50 edits using seeds 42–91. Each score compares
the source and edited images against the instruction.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model krea2_reid
```
