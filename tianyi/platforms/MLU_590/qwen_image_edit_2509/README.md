# Qwen-Image-Edit-2509 on MLU590

Qwen-Image-Edit-2509 edits a photo from a text instruction. Each layer runs
in BF16 on one MLU590. To save device memory, the pipeline transfers weights
from the host as each layer runs. The CPU generates the initial noise.

## Inference

The first run downloads the [checkpoint](https://huggingface.co/Qwen/Qwen-Image-Edit-2509/tree/d3968ef930e841f4c73640fb8afa3b306a78167e).
Both platforms use the [same settings](../../../models/qwen_image_edit_2509/config.json)
with 40 steps, true CFG 4, guidance 1 and a single space as the negative prompt.

Example input · [castle.jpg](../../../models/qwen_image_edit_2509/castle.jpg)

```bash
bash tianyi/platforms/MLU_590/qwen_image_edit_2509/run.sh \
  --image /workspace/tianyi/models/qwen_image_edit_2509/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/qwen_image_edit_2509/clay.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_image_edit_2509
```

[ImgEdit-Bench](../../../../evaluation/imgedit/README.md) pairs each of
50 source images with its original instruction and seeds 42–91. ImgEdit
Judge scores each edit on three criteria. The normalized score is saved in
`outputs/qwen_image_edit_2509/imgedit50-mlu590/metrics.json`.
