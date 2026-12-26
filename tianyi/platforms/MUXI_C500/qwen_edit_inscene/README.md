# FlyMyAI InScene on MetaX C500

[InScene](https://huggingface.co/flymy-ai/qwen-image-edit-inscene-lora)
is a LoRA for [Qwen Image Edit](https://huggingface.co/Qwen/Qwen-Image-Edit).
It changes the viewpoint or action in a photo while keeping the scene recognizable.

## Inference

[Build the shared image](../README.md#setup), select one C500. The first run downloads the base model and LoRA from
Hugging Face.

Example input · [mug.png](../../../models/qwen_edit_inscene/mug.png)

```sh
bash tianyi/platforms/MUXI_C500/qwen_edit_inscene/run.sh \
  --image /workspace/tianyi/models/qwen_edit_inscene/mug.png \
  --prompt 'Place the mug on a wooden table near a window.' \
  --seed 42 --output /outputs/edited.png
```

The [shared image loader](../../../models/qwen_edit_inscene/infer.py) fits
the RGB input within 768 × 768 without enlarging it. InScene uses BF16,
sequential CPU offload, 30 steps and true CFG 4. On C500 a Triton kernel
normalizes the VAE features across channels.

## Evaluation

Run [ImgEdit](../../../../evaluation/imgedit/MUXI_C500.md#flymyai-inscene-on-metax-c500)
on the same card. The evaluator downloads the benchmark and Judge from
Hugging Face, generates 50 edits and scores each against its input and instruction.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_inscene
```
