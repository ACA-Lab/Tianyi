# PhotoMaker V2 on MLU590

PhotoMaker V2 generates a portrait from a prompt and a reference face. It uses FP16 SDXL with the V2 adapter and a buffalo_l face embedding. Put the `img` trigger after the person noun in the prompt. [Author code](https://github.com/TencentARC/PhotoMaker/tree/060b4fcb10b76a4554edf565d6106b7e36c968f0) · [Adapter weights](https://huggingface.co/TencentARC/PhotoMaker-V2/tree/f5a1e5155dc02166253fa7e29d13519f5ba22eac)

Place the reference photo in `outputs/` before running inference. The shared MLU590 image downloads the pinned SDXL base from ModelScope and the adapter and face weights from Hugging Face.

```bash
bash tianyi/platforms/MLU_590/photomaker_v2/run.sh --image /outputs/reference.jpg \
    --prompt 'a portrait photo of a person img in a garden' --output /outputs/portrait.png
```

```bash
python3 evaluation/coco_face_identity/evaluate_MLU590.py --model photomaker_v2
```

The benchmark uses the author's Lenna reference and 100 COCO val2014 person captions. It generates 512×768 images with 12 Euler steps and merges the face embedding from step 3. The shared CPU antelopev2 scorer compares the largest face with the reference and records a zero when detection fails. Results are in `outputs/photomaker_v2/metrics.json`. [COCO Captions](https://cocodataset.org/#captions-2015)
