# Kolors FaceID Plus on MetaX C500

Kolors FaceID Plus generates portraits from a reference face and a text
prompt. A100 and C500 use the same Kolors base, FaceID Plus adapter and
InsightFace antelopev2 model. The pipeline uses FP16 inference, FP32 VAE
decoding, 20 Euler steps and guidance 5 at 768 × 768.
[Author implementation](https://github.com/Kwai-Kolors/Kolors/tree/038818d244ed103056abd10f429729a26af4d239/ipadapter_FaceID) · [Published adapter](https://huggingface.co/Kwai-Kolors/Kolors-IP-Adapter-FaceID-Plus)

## Inference

Build the shared C500 image, select the allocated render node. The launcher downloads the pinned
weights the first time it runs.
[C500 setup](../whitebox_cartoonizer/README.md)

Example input · [portrait.jpg](../../../models/kolors_faceid_plus/portrait.jpg)

```sh
bash tianyi/platforms/MUXI_C500/kolors_faceid_plus/run.sh \
  --image /workspace/tianyi/models/kolors_faceid_plus/portrait.jpg \
  --prompt 'Portrait in daylight' \
  --seed 42 --output /outputs/portrait.png
```

## Evaluation

Both platforms use 100 fixed COCO val2014 captions, a shared reference
portrait and seeds 42 through 141. The CPU evaluator measures mean face
identity cosine and assigns zero to samples with no detectable face. The
archived scores were **0.76596** on C500 and **0.73653** on A100.
[COCO face identity evaluation](../../../../evaluation/coco_face_identity/README.md)

```sh
python3 -m evaluation.coco_face_identity.evaluate_MUXIC500 --model kolors_faceid_plus
```
