# FLUX.2 Klein 9B Face Swap

This release uses the V5 rank-64, step-800 adapter selected by the scored run. It loads the distilled FLUX.2 Klein 9B base in BF16 with sequential CPU offload. The original settings resize the two RGB reference images to 512 × 512, generate at that same size and use 25 steps, guidance 2.5 and a CPU generator. The base requires Hugging Face access to the gated model and a logged-in local cache. [Adapter](https://huggingface.co/ilkerzgi/face-swap/tree/d83f416b5015e0d59a7714c55dc8eea59ae27da8) · [Base and access terms](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B/tree/92196c8e11f7b6cf2b7493e037d8c5345c559216)

Example inputs · [avatar.png](avatar.png) · [mannequin.png](mannequin.png)

```sh
bash tianyi/models/klein_9b_synvis_face_swap/run.sh \
  --image /workspace/tianyi/models/klein_9b_synvis_face_swap/avatar.png \
          /workspace/tianyi/models/klein_9b_synvis_face_swap/mannequin.png \
  --prompt 'Replace the face in the second image with the face from the first image.' \
  --seed 42 --output /outputs/result.png
```

## Evaluation

```sh
python3 -m evaluation.synvis_faces.evaluate --model klein_9b_synvis_face_swap
```

Run `M000890-edit-05` scored 50 ordered synthetic source-face/target-person pairs on one A100-SXM4-40GB. The mean was **3.91/5 (0.782)**. [Dataset and Judge](../../../evaluation/synvis_faces/README.md)
