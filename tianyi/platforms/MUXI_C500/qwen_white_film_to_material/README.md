# Qwen White Film to Material on MetaX C500

[White Film to Material](https://huggingface.co/dx8152/Qwen-Image-Edit-2509-White_film_to_rendering/tree/20cb339255bdaa3f86f180e478603e444265d396) adds surface materials to a white model.
It uses [Qwen-Image-Edit](https://huggingface.co/Qwen/Qwen-Image-Edit/tree/ac7f9318f633fc4b5778c59367c8128225f1e3de)
and the [Lightning 8-step V1.1 adapter](https://huggingface.co/lightx2v/Qwen-Image-Lightning/tree/e74da8d4e71a54b341de86aa9f8d2509165aa513) at unit scale. The pipeline uses BF16 and sequential CPU offload.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the assigned render node. The first run downloads the weights from Hugging Face.

Example input · [mug.png](../../../models/qwen_white_film_to_material/mug.png)

```sh
bash tianyi/platforms/MUXI_C500/qwen_white_film_to_material/run.sh \
  --image /workspace/tianyi/models/qwen_white_film_to_material/mug.png \
  --prompt 'Render this mug in brushed brass.' \
  --seed 42 --output /outputs/edit.png
```

The runner fits the input within 768 × 768 using Lanczos resampling
and preserves the aspect ratio.
Sampling uses 8 steps, true CFG 1 and CPU-generated noise.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) uses 50 edits with seeds
42–91. The normalized score was **0.766** on C500 and **0.754** on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_white_film_to_material
```
