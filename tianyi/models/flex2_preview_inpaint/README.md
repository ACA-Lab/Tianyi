# Flex.2 Preview Inpaint

Flex2Conditioner uses RMBG-2.0 masks derived from the ImgEdit source images. The benchmark makes the predicted background editable for background changes and additions, and the foreground editable for the remaining categories. A standalone request edits the foreground. The Judge scores the generated image against the original image and instruction. [Mask predictor](../kolors_inpainting/README.md) · [FlexTools](https://github.com/ostris/ComfyUI-FlexTools/tree/beae587bfab42a25669feeca215adb645bbc8012)

The BF16 workflow generates 1024 × 1024 images on one A100 with 50 Euler steps, the simple scheduler, guidance embedding 3.5 and sampler CFG 1. [Checkpoint](https://huggingface.co/ostris/Flex.2-preview/tree/04512ad16ef6072afba83ec30fa2f1ea95cd5636) · [Workflow](workflow.json)

Example input · [castle.jpg](castle.jpg)

```bash
bash tianyi/models/flex2_preview_inpaint/run.sh --image /workspace/tianyi/models/flex2_preview_inpaint/castle.jpg --prompt 'Transfer the image into a claymation style.' --seed 42 --output /outputs/edited.png
python3 evaluation/imgedit/evaluate.py --model flex2_preview_inpaint
```

Run `M001481-edit-08` scored 50 outputs. The archived Judge mean was **2.41/5 (0.482)**. Fourteen responses violated the rubric ordering constraint and retained their recorded scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
