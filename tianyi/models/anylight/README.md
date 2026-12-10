# AnyLight

AnyLight applies lighting from a Blender render to the same subject in a Material Preview image. The A100 CUDA 12.4 launcher downloads the Qwen Image Edit 2511 base, AnyLight LoRA and eight-step Lightning LoRA from Hugging Face. [Model and usage](https://huggingface.co/lilylilith/QIE-2511-MP-AnyLight/tree/ad3ce5f3602542cc2cfae8db9616f8712e0d025c)

Example inputs · [material-preview.jpg](material-preview.jpg) · [warm-studio.jpg](warm-studio.jpg)

```bash
GPU_ID=0 tianyi/models/anylight/run.sh \
    --image /workspace/tianyi/models/anylight/material-preview.jpg /workspace/tianyi/models/anylight/warm-studio.jpg \
    --prompt "Apply the lighting from image 2 to image 1." \
    --seed 42 --output /outputs/relighting.png
```

## Evaluation

```bash
GPU_ID=0 python3 -m evaluation.anylight.evaluate --model anylight
```

The evaluation takes the first 50 matching image and mesh IDs from the Barbie Dolls shard of [Tencent HY3D-Bench](https://huggingface.co/datasets/tencent/HY3D-Bench/tree/61bf79ec51ea70a98a2ce1bba49240781ca6f4d0). Each pair depicts the same subject and pose, so the reference changes lighting while keeping geometry fixed. The evaluator downloads the two source archives, creates the Material Preview images with the author's LoRA, renders the meshes in Blender Cycles 5.2.5, and scores the relit images with ImgEdit Judge. The dataset's [license and third-party terms](https://huggingface.co/datasets/tencent/HY3D-Bench/blob/61bf79ec51ea70a98a2ce1bba49240781ca6f4d0/LICENSE-Dataset.txt) apply.

The archived Judge score was **0.728** (3.64/5) across lighting fidelity, subject and pose preservation, and visual quality. The Judge exceeded its requested score order on 44 pairs. Regenerated inputs can differ at the pixel level. To replay the exact archived inputs, place the 50 `NN_image1_material_preview.png` and 50 `NN_image2_blender_cycles.png` files in `outputs/anylight/anylight50/frozen_inputs`. The evaluator checks their hashes against the frozen manifest.
