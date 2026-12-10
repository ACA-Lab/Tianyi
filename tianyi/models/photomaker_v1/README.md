# PhotoMaker V1

PhotoMaker V1 uses FP16 SDXL and the V1 identity adapter. The archived A100 run used 16 Euler steps at 512 × 768 with identity merging from step 3. Include the `img` trigger after the person noun. The adapter repeats identity embeddings when the two SDXL text encoders supply twice as many prompt rows. [Author code](https://github.com/TencentARC/PhotoMaker/tree/060b4fcb10b76a4554edf565d6106b7e36c968f0) · [Model weights](https://huggingface.co/TencentARC/PhotoMaker/tree/f68f8e6309bf213d28d68230abff0ccc92de9f30)

Example input · [portrait.jpg](portrait.jpg)

```bash
bash tianyi/models/photomaker_v1/run.sh --image /workspace/tianyi/models/photomaker_v1/portrait.jpg \
    --prompt 'a portrait photo of a person img in a garden' --output /outputs/portrait.png
python3 evaluation/coco_face_identity/evaluate.py --model photomaker_v1
```

The 100-caption COCO val2014 evaluation uses the author's Lenna reference and CPU buffalo_l scoring. The archived coverage-adjusted cosine mean was **0.070222** with **84/100** faces detected. [COCO Captions](https://cocodataset.org/#captions-2015)
