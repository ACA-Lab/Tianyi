# Edit-R1 Qwen Image Edit 2509 on MetaX C500

[Edit-R1](https://huggingface.co/chestnutlzj/Edit-R1-Qwen-Image-Edit-2509) applies a text instruction to a source image. The runner loads the LoRA at scale 1.0 on [Qwen Image Edit 2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509). It passes the original RGB image and lets the pipeline select the output size.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads both models from Hugging Face.

Example input · [castle.jpg](../../../models/edit_r1_qwen_2509/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/edit_r1_qwen_2509/run.sh \
  --image /workspace/tianyi/models/edit_r1_qwen_2509/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edit_r1.png
```

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) scores 50 edits with CPU seeds 42–91. Both platforms use BF16, sequential CPU offload, 40 steps, true CFG 4 and guidance 1.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model edit_r1_qwen_2509
```
