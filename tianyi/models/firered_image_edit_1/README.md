# FireRed Image Edit 1.0

FireRed loads its own Qwen Image Edit Plus components in BF16. The five vision token IDs come from the release's nested text encoder configuration. Each request passes the original RGB image, frozen instruction and a CPU seed. Sampling uses 384 × 384 output, 20 steps, true CFG 4 and the negative prompt `blurry, distorted`. The scored environment used sequential CPU offload, Diffusers 0.36.0 and Transformers 4.51.3. [Model revision](https://huggingface.co/FireRedTeam/FireRed-Image-Edit-1.0/tree/0aea9d520c801c9f4b691cc92f736a7a8628e6a2)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/firered_image_edit_1/run.sh \
  --image /workspace/tianyi/models/firered_image_edit_1/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model firered_image_edit_1
```

Archived run `M000665-edit-03` scored 50 images on one A100. Its ImgEdit Judge mean was **3.37/5 (0.674)**. Twelve responses violated the rubric’s ordering constraint and retained their recorded scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
