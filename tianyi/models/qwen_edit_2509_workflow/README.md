# Qwen Edit 2509 Workflow

Edit a source image with native ComfyUI nodes on one A100. The archived route
uses the BF16 Qwen-Image-Edit-2509 base, the dx8152 DiffSynth ControlNet and
Lightning V1.1 at eight steps. The workflow applies a full-frame mask and
reads the image at its source dimensions.

Example input · [castle.jpg](castle.jpg)

```bash
bash tianyi/models/qwen_edit_2509_workflow/run.sh \
    --image /workspace/tianyi/models/qwen_edit_2509_workflow/castle.jpg --prompt "Render this scene as a watercolor." \
    --seed 42 --output outputs/edited.png
```

```bash
python3 -m evaluation.imgedit.evaluate --model qwen_edit_2509_workflow
```

The archived ImgEdit50 mean was **4.01 / 5 = 0.802**.
[Workflow weights](https://huggingface.co/dx8152/Qwen-Edit-2509-workflow/tree/fde42efefb0e283ffa7ecbd09fe7d24a4c2ef6ce) · [Base](https://huggingface.co/Qwen/Qwen-Image-Edit-2509/tree/d3968ef930e841f4c73640fb8afa3b306a78167e)
