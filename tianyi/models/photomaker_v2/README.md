# PhotoMaker V2

PhotoMaker V2 uses FP16 SDXL, the V2 adapter and a buffalo_l face embedding. The archived run used one reference photo and 12 Euler steps with identity merging from step 3. Include the `img` trigger after the person noun. [Author code](https://github.com/TencentARC/PhotoMaker/tree/060b4fcb10b76a4554edf565d6106b7e36c968f0) · [Model weights](https://huggingface.co/TencentARC/PhotoMaker-V2/tree/f5a1e5155dc02166253fa7e29d13519f5ba22eac)

Example input · [portrait.jpg](portrait.jpg)

```bash
bash tianyi/models/photomaker_v2/run.sh --image /workspace/tianyi/models/photomaker_v2/portrait.jpg \
    --prompt 'a portrait photo of a person img in a garden' --output /outputs/portrait.png
python3 evaluation/coco_face_identity/evaluate.py
```

The evaluation selects 100 person captions from COCO val2014 and uses the author's Lenna reference. CPU antelopev2 compares the largest detected face with the reference and assigns a zero when detection fails. The archived mean was **0.091536** with **77/100** faces detected. [COCO Captions](https://cocodataset.org/#captions-2015)
