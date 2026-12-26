# Qwen Edit 2511 Object Adder on MetaX C500

The [Object Adder adapter](https://huggingface.co/prithivMLmods/Qwen-Image-Edit-2511-Object-Adder)
adds an object to an existing scene with [Qwen Image Edit 2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511).
It reads the full RGB image and renders a 768 × 768 result.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` to the allocated render node.
The first run downloads the weights from Hugging Face.

Example input · [bench.jpg](../../../models/qwen_edit_2511_object_adder/bench.jpg)

```sh
bash tianyi/platforms/MUXI_C500/qwen_edit_2511_object_adder/run.sh \
  --image /workspace/tianyi/models/qwen_edit_2511_object_adder/bench.jpg \
  --prompt 'Add a red umbrella beside the bench.' \
  --seed 42 --output /outputs/result.png
```

The [A100 configuration](../../../models/qwen_edit_2511_object_adder/config.json)
uses 20 steps, true CFG 1 and adapter weight 1. Both platforms use BF16,
sequential CPU offload and the Diffusers 0.36 pipeline.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) uses 50 instructions and CPU seeds 42–91. ImgEdit Judge scores
the source image, instruction and generated image together.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_2511_object_adder
```
