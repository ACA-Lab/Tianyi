# Flex.2 Preview on MLU590

[Flex.2 Preview](https://huggingface.co/ostris/Flex.2-preview/tree/04512ad16ef6072afba83ec30fa2f1ea95cd5636)
edits a source image with a text instruction and a mask. The launcher
downloads the model and the [RMBG-2.0 mask predictor](https://huggingface.co/1038lab/RMBG-2.0).
RMBG runs on the CPU. Flex.2 runs on the MLU in BF16.

## Inference

Use the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).

The [A100 inpainting workflow](../../../models/flex2_preview_inpaint/workflow.json)
uses 50 Euler steps at 1024 × 1024, guidance 3.5 and sampler CFG 1.

Example input · [castle.jpg](../../../models/flex2_preview_inpaint/castle.jpg)

```bash
bash tianyi/platforms/MLU_590/flex2_preview/run.sh \
  --image /workspace/tianyi/models/flex2_preview_inpaint/castle.jpg \
  --prompt 'Transfer the image into a claymation style.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) uses 50 source images
and seeds 42–91. The workflow masks the background for background changes
and additions, and the foreground for other edits. The judge scores the
edited image against the original instruction.

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model flex2_preview
```
