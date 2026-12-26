# Qwen Multiple Angles on MetaX C500

[Multiple Angles](https://huggingface.co/dx8152/Qwen-Edit-2509-Multiple-angles/tree/c342b0e746c3a3275af1a4a0c6ae78e0e4802531) changes the viewpoint of an object.
It uses [Qwen-Image-Edit-2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509/tree/d3968ef930e841f4c73640fb8afa3b306a78167e)
and the [Lightning 8-step V1.1 adapter](https://huggingface.co/lightx2v/Qwen-Image-Lightning/tree/e74da8d4e71a54b341de86aa9f8d2509165aa513) at unit scale. The pipeline uses BF16 and sequential CPU offload.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the assigned render node. The first run downloads the weights from Hugging Face.

Example input · [mug.png](../../../models/qwen_edit_multiple_angles/mug.png)

```sh
bash tianyi/platforms/MUXI_C500/qwen_edit_multiple_angles/run.sh \
  --image /workspace/tianyi/models/qwen_edit_multiple_angles/mug.png \
  --prompt 'Place the mug on a wooden table near a window.' \
  --seed 42 --output /outputs/edit.png
```

The runner fits the input within 896 × 512 using Lanczos resampling
and preserves the aspect ratio.
Sampling uses 8 steps, true CFG 1 and CPU-generated noise.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) uses 50 edits with seeds
42–91. The normalized score was **0.724** on C500 and **0.702** on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_multiple_angles
```
