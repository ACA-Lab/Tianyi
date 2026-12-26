# AnyLight on MetaX C500

AnyLight transfers lighting from a Blender render to a Material Preview
image of the same subject. Both platforms use Qwen Image Edit 2511 in BF16
with the AnyLight and eight-step Lightning adapters at strength 1.0. The
sampler uses the same FlowMatch Euler schedule, guidance 1.0 and a CPU seed
generator. The shorter input side is scaled to 1080 pixels for sampling.
[Author weights](https://huggingface.co/lilylilith/QIE-2511-MP-AnyLight/tree/ad3ce5f3602542cc2cfae8db9616f8712e0d025c)

## Inference

Build the shared C500 image and select the allocated render node. The
launcher downloads the base model and both adapters from Hugging Face.
[C500 setup](../whitebox_cartoonizer/README.md)

Example inputs · [material-preview.jpg](../../../models/anylight/material-preview.jpg) · [warm-studio.jpg](../../../models/anylight/warm-studio.jpg)

```sh
bash tianyi/platforms/MUXI_C500/anylight/run.sh \
  --image /workspace/tianyi/models/anylight/material-preview.jpg \
          /workspace/tianyi/models/anylight/warm-studio.jpg \
  --prompt 'Apply the lighting from image 2 to image 1.' \
  --seed 42 --output /outputs/relighting.png
```

## Evaluation

The evaluation uses 50 character pairs and measures lighting transfer,
subject and pose preservation, and visual quality.
[HY3D-Bench evaluation](../../../../evaluation/anylight/README.md)

```sh
python3 -m evaluation.anylight.evaluate_MUXIC500 --model anylight
```
