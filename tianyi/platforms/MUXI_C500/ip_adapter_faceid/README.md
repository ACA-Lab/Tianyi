# IP-Adapter FaceID on MetaX C500

IP-Adapter FaceID generates portraits conditioned on the face in a reference
image. Both platforms use the Realistic Vision V5.1 base, MSE VAE and FaceID
adapter in FP16. The sampler uses DDIM, 30 steps, guidance 7.5, adapter scale
1.0 and a 512 × 768 image. C500 runs the Buffalo-L face encoder on CPU.
[FaceID weights](https://huggingface.co/h94/IP-Adapter-FaceID) · [Base weights](https://huggingface.co/SG161222/Realistic_Vision_V5.1_noVAE) · [VAE weights](https://huggingface.co/stabilityai/sd-vae-ft-mse)

## Inference

Build the shared C500 image and select the allocated render node. The first run downloads the pinned weights.
[C500 setup](../whitebox_cartoonizer/README.md)

Example input · [portrait.jpg](../../../models/ip_adapter_faceid/portrait.jpg)

```sh
bash tianyi/platforms/MUXI_C500/ip_adapter_faceid/run.sh \
  --image /workspace/tianyi/models/ip_adapter_faceid/portrait.jpg \
  --prompt 'A portrait in a garden in afternoon light' \
  --seed 42 --output /outputs/portrait.png
```

## Evaluation

Both platforms use 100 COCO val2014 captions and the same face reference.
AntelopeV2 detected a face in 97 of the 100 C500 outputs. The three images
without a detection each scored zero. The mean cosine similarity over all
100 images was 0.451553 on C500 and 0.458718 on A100.
[COCO identity evaluation](../../../../evaluation/coco_face_identity/README.md)

```sh
python3 -m evaluation.coco_face_identity.evaluate_MUXIC500 --model ip_adapter_faceid
```
