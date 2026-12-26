# FireRed Image Edit 1.0 on MLU590

FireRed edits an RGB image from a text instruction using Qwen Image Edit Plus. The archived recipe uses BF16, 384 × 384 output, 20 FlowMatch Euler steps, true CFG 4 and a CPU seed. The model uses sequential CPU offload on one MLU590. [Model revision](https://huggingface.co/FireRedTeam/FireRed-Image-Edit-1.0/tree/0aea9d520c801c9f4b691cc92f736a7a8628e6a2)

Use the shared `tianyi:mlu590-comfyui` image.

Example input · [castle.jpg](../../../models/firered_image_edit_1/castle.jpg)

```sh
tianyi/platforms/MLU_590/firered_image_edit_1/run.sh \
  --image /workspace/tianyi/models/firered_image_edit_1/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --output /outputs/edited.png
```

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model firered_image_edit_1
```

The evaluation uses the same 50 images, instructions, seeds and scoring prompts as A100. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)
