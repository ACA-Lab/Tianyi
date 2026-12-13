# Make-It-Animatable on MLU590

[Make-It-Animatable](https://huggingface.co/jasongzy/Make-It-Animatable/tree/ca0daf6cb164f939e77bf32667513fc7558d5f98)
predicts a skeleton for a triangle mesh. This entry runs the joint predictor
in FP32 on one MLU590. It samples 32,768 surface points and predicts the head
and tail of each of the 52 Mixamo joints.

## Inference

Save the mesh as `outputs/mesh.npz` with `vertices` (N × 3 coordinates) and
`faces` (M × 3 vertex indices). The first run downloads the joints checkpoint
from Hugging Face.

```bash
bash tianyi/platforms/MLU_590/make_it_animatable/run.sh \
  --mesh /outputs/mesh.npz --seed 923 --output /outputs/joints.npz
```

The result contains normalized `heads` and `tails`. Multiply by `scale` and
add `center` to recover the mesh coordinates.

## Evaluation

The evaluator downloads [Articulation XL2](https://huggingface.co/datasets/RobertRussell/Articulation-XL2-human-pose-augmented/tree/943909af3e4ae61606c2b448a17c81d2fe9a87bd)
and selects the [same ten meshes as A100](../../../../evaluation/articulation_xl2/fixtures.json).
It uses seeds 923–932 for surface sampling and reports mean bone-to-bone
Chamfer distance. Lower values indicate a closer match to the reference skeleton.

```bash
python3 evaluation/articulation_xl2/evaluate_MLU590.py --model make_it_animatable
```

Predictions and metrics are saved in `outputs/make_it_animatable/articulation_xl2-mlu590/`.
