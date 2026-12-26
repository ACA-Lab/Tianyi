# ThisPerson for Qwen Image Edit 2509

M000140 uses the ThisPerson LoRA at weight 0.8 with Qwen Image Edit 2509 in BF16 on one A100. Each source is converted to RGB and resized to 512 × 512 with Pillow. The pipeline uses sequential CPU offload, 12 steps, true CFG 4 and a single space for the negative prompt. [Adapter](https://huggingface.co/AmirKerr/ThisPerson/tree/dcc50b7687ff3a2b967ad50348e4779f9f0dfc8a) · [Base](https://huggingface.co/Qwen/Qwen-Image-Edit-2509/tree/d3968ef930e841f4c73640fb8afa3b306a78167e)

Example input · [portrait.jpg](portrait.jpg)

```sh
bash tianyi/models/qwen_edit_thisperson/run.sh \
  --image /workspace/tianyi/models/qwen_edit_thisperson/portrait.jpg \
  --prompt 'Change the background to a garden.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate.py --model qwen_edit_thisperson
```

The formal run used the 50 frozen ImgEdit-Bench images and original instructions, CPU generator seeds 42–91, Diffusers 0.39.0 and Transformers 4.56.0. The archived judge mean was **3.50/5 = 0.700**. Seventeen responses violated the rubric's score-order rule and remained in the reported mean. [Evaluation protocol](../../../evaluation/imgedit/README.md)
