# FireRed Image Edit 1.1 on MLU590

FireRed 1.1 edits an RGB image from a text instruction. Quanto quantizes the text encoder and transformer weights to INT8 and keeps the output projection in BF16. The pipeline takes the original image dimensions and uses 40 steps, true CFG 4 and a CPU seed. [Model revision](https://huggingface.co/FireRedTeam/FireRed-Image-Edit-1.1/tree/3bc3f2a12722fd9883eb6357500de191d56baaf5)

Use the shared `tianyi:mlu590-comfyui` image.

Example input · [castle.jpg](../../../models/firered_image_edit_1_1/castle.jpg)

```sh
tianyi/platforms/MLU_590/firered_image_edit_1_1/run.sh \
  --image /workspace/tianyi/models/firered_image_edit_1_1/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --output /outputs/edited.png
```

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model firered_image_edit_1_1
```

The evaluation uses the frozen 50-image ImgEdit set and the same Judge prompts as A100. [ImgEdit scoring](../../../../evaluation/imgedit/README.md)
