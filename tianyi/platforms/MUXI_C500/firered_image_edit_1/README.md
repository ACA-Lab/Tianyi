# FireRed Image Edit 1.0 on MetaX C500

FireRed follows text instructions to edit a source image. It loads the original RGB input and uses the same BF16 weights, CPU seed, 384 × 384 output, 20 denoising steps and true CFG of 4 as the A100 run. The negative prompt is `blurry, distorted`. The runner downloads the weights on first use. [FireRed weights](https://huggingface.co/FireRedTeam/FireRed-Image-Edit-1.0/tree/0aea9d520c801c9f4b691cc92f736a7a8628e6a2)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated C500 render node. [C500 setup](../whitebox_cartoonizer/README.md)

Example input · [castle.jpg](../../../models/firered_image_edit_1/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/firered_image_edit_1/run.sh \
  --image /workspace/tianyi/models/firered_image_edit_1/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

The evaluation downloads the fixed ImgEdit subset and Judge from Hugging Face. It generates the edits on C500 and scores them with the BF16 Judge on CPU using SDPA. The 50-image score was **0.694** on C500 and **0.674** on A100. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model firered_image_edit_1
```
