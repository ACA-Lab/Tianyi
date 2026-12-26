# FLUX.2 Klein 9B Face Swap on Ascend 910B

Sign in to Hugging Face with access to [Klein 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B). The [V5 adapter](https://huggingface.co/ilkerzgi/face-swap) takes the source face first and the target portrait second.

```sh
tianyi/platforms/Ascend_910B/klein_9b_synvis_face_swap/run.sh \
  --image /outputs/source.png /outputs/target.png \
  --prompt "face_swap: transfer the face in Picture 1 to the person in Picture 2." \
  --output /outputs/result.png
```

Score 50 pairs of synthetic [Syn-Vis](https://huggingface.co/datasets/retowyss/Syn-Vis-v0) portraits.

```sh
python3 -m evaluation.synvis_faces.evaluate_ascend910b --model klein_9b_synvis_face_swap
```
