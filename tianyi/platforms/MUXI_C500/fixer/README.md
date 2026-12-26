# NVIDIA Fixer on MetaX C500

Fixer reduces reconstruction artifacts in rendered images. Both platforms
use the same pretrained model, BF16 inference, timestep 250, and the request
seed. It processes one image at 1024 × 576 and returns it at the source size.
[Author code](https://github.com/nv-tlabs/Fixer/tree/b39dfcaf4eeec90dc943b057ff368c16252c6c6e) · [Published weights](https://huggingface.co/nvidia/Fixer/tree/ca20a25b55baa15dfc557db4c9b99168da8c2e14)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated card.
The model downloads its checkpoints on first use.
[C500 setup](../whitebox_cartoonizer/README.md)

Example input · [render.jpg](../../../models/fixer/render.jpg)

```sh
bash tianyi/platforms/MUXI_C500/fixer/run.sh \
  --image /workspace/tianyi/models/fixer/render.jpg --seed 42 \
  --output /outputs/fixed.png
```

## Evaluation

Both platforms use the frozen 50 ImgEdit inputs and evaluate the generated
image against its source and instruction. Fixer uses the source image for
inference and the Judge uses the instruction for scoring. The archived
normalized scores were **0.452** on C500 and **0.458** on A100.
[ImgEdit evaluation](../../../../evaluation/imgedit/README.md)

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model fixer
```
