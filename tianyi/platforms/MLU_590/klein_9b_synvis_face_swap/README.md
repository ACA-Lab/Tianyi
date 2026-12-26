# FLUX.2 Klein 9B Face Swap on MLU590

The [V5 LoRA](https://huggingface.co/ilkerzgi/face-swap) takes the face
from the first synthetic portrait and keeps the pose, clothing and scene
of the second. Accept the [Klein 9B access terms](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B)
and sign in to Hugging Face before running the model. The runner downloads
both checkpoints and runs the BF16 layers on the MLU, offloading idle
layers to host memory.

Place two portraits in the directory mounted as `/outputs`. Both inputs
are resized to 512 × 512. Sampling uses 25 steps and guidance 2.5.

```sh
bash tianyi/platforms/MLU_590/klein_9b_synvis_face_swap/run.sh \
  --image /outputs/face.png /outputs/person.png \
  --prompt "face_swap: take the face from Picture 1 and swap it onto the person in Picture 2." \
  --seed 42 --output /outputs/result.png
```

The [Syn-Vis evaluation](../../../../evaluation/synvis_faces/README.md)
downloads 50 fixed portrait pairs, generates one edit per pair and scores
each result against both inputs with the ImgEdit Judge.

```sh
python3 evaluation/synvis_faces/evaluate_MLU590.py --model klein_9b_synvis_face_swap
```
