# Krea 2 ReID on MetaX C500

[Krea 2 ReID](https://huggingface.co/yijunwang2/krea2-reid) keeps a person's
identity while changing the scene or clothing. It combines
[Krea 2 Turbo](https://huggingface.co/krea/Krea-2-Turbo) with a rank-32 LoRA
and the [Qwen3-VL processor](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct).

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` to the allocated render node.
Place a source photo in `outputs/input.jpg`. The first run downloads the weights from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/krea2_reid/run.sh \
  --image /outputs/input.jpg --prompt 'Keep the same person and change the background to a garden.' \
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
