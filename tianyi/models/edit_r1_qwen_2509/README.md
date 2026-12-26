# Edit-R1 Qwen Image Edit 2509

The 2509 Edit-R1 adapter runs at weight 1 on the Qwen 2509 base with sequential CPU offload. Sampling supplies one original RGB image, its unchanged instruction, a single-space negative prompt and its CPU seed. Generation uses 40 steps, true CFG 4, guidance 1 and one output per request. The run used Diffusers 0.36.0 and Transformers 4.56.0. [Adapter revision](https://huggingface.co/chestnutlzj/Edit-R1-Qwen-Image-Edit-2509/tree/6f58a70502ea6560da338c5af91d7a3d156077ee) · [Base revision](https://huggingface.co/Qwen/Qwen-Image-Edit-2509/tree/d3968ef930e841f4c73640fb8afa3b306a78167e)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/edit_r1_qwen_2509/run.sh \
  --image /workspace/tianyi/models/edit_r1_qwen_2509/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model edit_r1_qwen_2509
```

Archived run `M000346-edit-17` scored 50 images on one A100. The ImgEdit Judge mean was **3.95/5 (0.790)**. The 15 responses that violated the rubric’s ordering constraint retained their recorded scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
