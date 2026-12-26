# Qwen Edit 2509 Multi-Angle Lighting

Qwen Image Edit Plus receives a source photograph followed by the grayscale map of the desired illumination. The LoRA weight is 1.0. The scored pipeline used BF16, sequential CPU offload and a CPU generator, with eight inference steps and guidance 2.5. The nondistilled pipeline reported that the guidance argument had no effect with the recorded conditioning. The native pipeline selected the output size for each photograph. [Adapter](https://huggingface.co/dx8152/Qwen-Edit-2509-Multi-Angle-Lighting/tree/a482aff27704ced5df6009c23ced59abc7348f4e) · [Base](https://huggingface.co/Qwen/Qwen-Image-Edit-2509/tree/d3968ef930e841f4c73640fb8afa3b306a78167e)

Example inputs · [material-preview.jpg](material-preview.jpg) · [warm-studio.jpg](warm-studio.jpg)

```sh
bash tianyi/models/qwen_multi_angle_lighting/run.sh \
  --image /workspace/tianyi/models/qwen_multi_angle_lighting/material-preview.jpg \
          /workspace/tianyi/models/qwen_multi_angle_lighting/warm-studio.jpg \
  --prompt 'Relight the first image using the lighting of the second image.' \
  --seed 42 --output /outputs/result.png
```

## Evaluation

```sh
python3 -m evaluation.mid_relighting.evaluate --model qwen_multi_angle_lighting
```

Run `M000547-edit-07` scored all 50 pairs on one A100-SXM4-40GB. The mean was **3.77/5 (0.754)**. All 50 Judge replies followed the dimension-order instruction. [Paired lighting inputs and scorer](../../../evaluation/mid_relighting/README.md)
