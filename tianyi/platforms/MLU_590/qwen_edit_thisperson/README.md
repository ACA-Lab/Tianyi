# ThisPerson on MLU590

ThisPerson is a LoRA for Qwen Image Edit 2509. It edits a reference image from a text instruction while aiming to preserve the person's identity. The shared image fetches the base and LoRA from pinned Hugging Face revisions and applies the adapter at weight 0.8. [Adapter](https://huggingface.co/AmirKerr/ThisPerson/tree/dcc50b7687ff3a2b967ad50348e4779f9f0dfc8a) · [Base](https://huggingface.co/Qwen/Qwen-Image-Edit-2509/tree/d3968ef930e841f4c73640fb8afa3b306a78167e)

## Inference

The runner resizes the RGB input to 512 × 512 and takes 12 BF16 denoising steps with true CFG 4. Sequential CPU offload transfers weights to the MLU as each layer runs. The CPU generator provides the initial noise.

Example input · [portrait.jpg](../../../models/qwen_edit_thisperson/portrait.jpg)

```sh
bash tianyi/platforms/MLU_590/qwen_edit_thisperson/run.sh \
  --image /workspace/tianyi/models/qwen_edit_thisperson/portrait.jpg \
  --prompt 'Change the background to a garden.' \
  --seed 42 --output /outputs/qwen_edit_thisperson/portrait.png
```

## Evaluation

The evaluation runs the 50 frozen ImgEdit instructions and scores the edited images with ImgEdit Judge on MLU590. The archived result was **3.50/5**, or **0.700**. [Evaluation protocol](../../../../evaluation/imgedit/README.md)

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_edit_thisperson
```
