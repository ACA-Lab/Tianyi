# FireRed Image Edit 1.1

M000667 loads the BF16 text encoder and transformer, quantizes their weights to INT8 with Quanto, and keeps the transformer's output projection in BF16. The Qwen Image Edit Plus pipeline runs on one A100 with VAE slicing and tiling. [Model](https://huggingface.co/FireRedTeam/FireRed-Image-Edit-1.1/tree/3bc3f2a12722fd9883eb6357500de191d56baaf5)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/firered_image_edit_1_1/run.sh \
  --image /workspace/tianyi/models/firered_image_edit_1_1/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model firered_image_edit_1_1
```

The archived run `M000667-edit-30` used each RGB image at its original size, 40 steps, true CFG 4, a one-space negative prompt, and CPU seeds 42–91. The ImgEdit Judge mean over 50 edits was **4.09/5 = 0.818**, including 12 responses with a score-order violation. [Evaluation protocol](../../../evaluation/imgedit/README.md)
