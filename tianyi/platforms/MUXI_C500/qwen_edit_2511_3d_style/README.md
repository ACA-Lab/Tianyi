# Qwen Edit 2511 3D Style on MetaX C500

The [3D Style adapter](https://huggingface.co/tori29umai/QwenImageEdit2511_LoRA) gives an image the appearance of a three-dimensional render.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` to the allocated render node.
The first run downloads the weights from Hugging Face.

Example input · [castle.jpg](../../../models/qwen_edit_2511_3d_style/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/qwen_edit_2511_3d_style/run.sh \
  --image /workspace/tianyi/models/qwen_edit_2511_3d_style/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/result.png
```

The BF16 pipeline uses the full input photo, a CPU generator and sequential CPU offload. It renders a 768×768 image in 20 steps with true CFG 1 and adapter weight 1.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) scores 50 edits against their source images and instructions.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_2511_3d_style
```
