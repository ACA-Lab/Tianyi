# Runware Qwen Image Edit on MetaX C500

The [Runware snapshot](https://huggingface.co/Runware/Qwen-Image-Edit) of Qwen Image Edit modifies a photo from a text instruction.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` to the allocated render node.
The first run downloads the weights from Hugging Face.

Example input · [castle.jpg](../../../models/runware_qwen_image_edit/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/runware_qwen_image_edit/run.sh \
  --image /workspace/tianyi/models/runware_qwen_image_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/result.png
```

The pipeline receives the full RGB source and uses sequential CPU offload.
Sampling runs for 50 steps in BF16 with true CFG 4 and a generator on the C500.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) compares 50 edited images with their original photos and instructions.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model runware_qwen_image_edit
```
