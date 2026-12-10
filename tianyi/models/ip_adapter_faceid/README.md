# IP-Adapter FaceID

Example input · [portrait.jpg](portrait.jpg)

```sh
tianyi/models/ip_adapter_faceid/run.sh --image /workspace/tianyi/models/ip_adapter_faceid/portrait.jpg \
  --prompt 'A portrait in a garden in afternoon light' --seed 42 \
  --output /outputs/portrait.png
```

The SD 1.5 [FaceID adapter](https://huggingface.co/h94/IP-Adapter-FaceID) uses a Buffalo-L face embedding and the archived Realistic Vision V5.1 base with the MSE VAE. The original A100 evaluation split the requests across eight GPUs.

```sh
python3 evaluation/coco_face_identity/evaluate.py --model ip_adapter_faceid
```

The evaluation generates 100 images from COCO val2014 captions with a fixed face reference. AntelopeV2 scores the largest face against the reference and assigns zero when detection fails. The archived mean cosine was **0.4587178632**, with 97 faces detected.
