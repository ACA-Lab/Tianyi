# Qwen Image Edit Face-to-Portrait on MetaX C500

[Face-to-Portrait](https://huggingface.co/DiffSynth-Studio/Qwen-Image-Edit-F2P) uses the step-40000 adapter to turn a face crop into a portrait. The runner resizes the source to 512 × 512, crops (125, 65, 385, 335) and resizes that crop to 512 × 512. It uses the same rectangle for every input.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads [Qwen Image Edit](https://huggingface.co/Qwen/Qwen-Image-Edit) and the adapter weights from Hugging Face.

Example input · [portrait.jpg](../../../models/qwen_face_to_portrait/portrait.jpg)

```sh
bash tianyi/platforms/MUXI_C500/qwen_face_to_portrait/run.sh \
  --image /workspace/tianyi/models/qwen_face_to_portrait/portrait.jpg \
  --prompt 'Change the background to a garden.' \
  --seed 42 --output /outputs/qwen_face_to_portrait.png
```

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) scores 50 edits against the original instructions. Both platforms use BF16, sequential CPU offload and [the same settings](../../../models/qwen_face_to_portrait/config.json) for 512 × 768 output, 16 steps and true CFG 4.0.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_face_to_portrait
```
