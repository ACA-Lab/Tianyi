# Qwen Edit 2509 Multi-Angle Lighting on MLU590

This LoRA relights a photograph to match a grayscale lighting map. Both platforms use Qwen Image Edit 2509 in BF16 with the same adapter at weight 1, native output sizing, eight sampling steps and a CPU seed. The MLU590 runtime transfers each layer to the card for inference. [Weights and A100 settings](../../../models/qwen_multi_angle_lighting/README.md)

Example inputs · [material-preview.jpg](../../../models/qwen_multi_angle_lighting/material-preview.jpg) · [warm-studio.jpg](../../../models/qwen_multi_angle_lighting/warm-studio.jpg)

```sh
bash tianyi/platforms/MLU_590/qwen_multi_angle_lighting/run.sh \
  --image /workspace/tianyi/models/qwen_multi_angle_lighting/material-preview.jpg \
          /workspace/tianyi/models/qwen_multi_angle_lighting/warm-studio.jpg \
  --prompt 'Relight the first image using the lighting of the second image.' \
  --seed 42 --output /outputs/relit.png
```

The 50 fixed pairs come from the MIT Multi-Illumination test set. The ImgEdit Judge receives the original photo, the lighting map and the generated image. [Dataset and scoring](../../../../evaluation/mid_relighting/README.md)

```sh
python3 evaluation/mid_relighting/evaluate_MLU590.py --model qwen_multi_angle_lighting
```
