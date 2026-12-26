# Qwen Edit 2509 Multi-Angle Lighting on MetaX C500

This model relights a source photograph using a grayscale illumination map of the same scene. Pass the source photograph first and the lighting map second. Both platforms use the BF16 Qwen Image Edit Plus pipeline, the LoRA at weight 1.0, sequential CPU offload, eight denoising steps, and a CPU-seeded generator. Both pass guidance 2.5 and let the pipeline choose the output size from the inputs. [Adapter](https://huggingface.co/dx8152/Qwen-Edit-2509-Multi-Angle-Lighting/tree/a482aff27704ced5df6009c23ced59abc7348f4e) · [Base](https://huggingface.co/Qwen/Qwen-Image-Edit-2509/tree/d3968ef930e841f4c73640fb8afa3b306a78167e)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to your allocated render node.

Example inputs · [material-preview.jpg](../../../models/qwen_multi_angle_lighting/material-preview.jpg) · [warm-studio.jpg](../../../models/qwen_multi_angle_lighting/warm-studio.jpg)

```sh
bash tianyi/platforms/MUXI_C500/qwen_multi_angle_lighting/run.sh \
  --image /workspace/tianyi/models/qwen_multi_angle_lighting/material-preview.jpg \
          /workspace/tianyi/models/qwen_multi_angle_lighting/warm-studio.jpg \
  --prompt 'Relight the first image using the lighting of the second image.' \
  --seed 42 --output /outputs/relit.png
```

The relighting evaluation prepares the same 50 paired inputs and uses the three-dimension ImgEdit Judge. [Dataset and evaluation](../../../../evaluation/mid_relighting/README.md)

```sh
python3 -m evaluation.mid_relighting.evaluate_MUXIC500 --model qwen_multi_angle_lighting
```
