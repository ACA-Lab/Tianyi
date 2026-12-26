# FLUX.2 Klein 9B Face Swap on MLU590

The [V5 LoRA](https://huggingface.co/ilkerzgi/face-swap) takes the face
from the first synthetic portrait and keeps the pose, clothing and scene
of the second. Accept the [Klein 9B access terms](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B)
and sign in to Hugging Face before running the model. The runner downloads
both checkpoints and runs the BF16 layers on the MLU, offloading idle
layers to host memory.

Both inputs
are resized to 512 × 512. Sampling uses 25 steps and guidance 2.5.

Example inputs · [avatar.png](../../../models/klein_9b_synvis_face_swap/avatar.png) · [mannequin.png](../../../models/klein_9b_synvis_face_swap/mannequin.png)

```sh
bash tianyi/platforms/MLU_590/klein_9b_synvis_face_swap/run.sh \
  --image /workspace/tianyi/models/klein_9b_synvis_face_swap/avatar.png \
          /workspace/tianyi/models/klein_9b_synvis_face_swap/mannequin.png \
  --prompt 'Replace the face in the second image with the face from the first image.' \
  --seed 42 --output /outputs/result.png
```

The [Syn-Vis evaluation](../../../../evaluation/synvis_faces/README.md)
downloads 50 fixed portrait pairs, generates one edit per pair and scores
each result against both inputs with the ImgEdit Judge.

```sh
python3 evaluation/synvis_faces/evaluate_MLU590.py --model klein_9b_synvis_face_swap
```
