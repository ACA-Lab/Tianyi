# Wan2.1 HuMo 17B Q4_K_S on MetaX C500

[HuMo](https://huggingface.co/VeryAladeen/Wan2_1-HuMo_17B-GGUF) animates a
person in a reference photo. This workflow takes an image and a caption.
It sets the audio features to zero and generates 33 frames at 832 × 480
and 25 fps.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the GGUF model, text
encoder and VAE from Hugging Face.

Example input · [person.jpg](../../../models/wan21_humo_17b_q4_k_s/person.jpg)

```sh
bash tianyi/platforms/MUXI_C500/wan21_humo_17b_q4_k_s/run.sh \
  --image /workspace/tianyi/models/wan21_humo_17b_q4_k_s/person.jpg \
  --prompt 'A person looks toward the camera.' \
  --seed 42 --output /outputs/clip.mp4
```

## Evaluation

The [COCO person evaluation](../../../../evaluation/humo_coco_person_vbench/README.md)
uses 15 images and captions, seeds 42–56, 50 Euler steps, shift 5 and
guidance 7. The CPU evaluator scores nine VBench I2V dimensions.

```sh
python3 -m evaluation.humo_coco_person_vbench.evaluate_MUXIC500 \
    --model wan21_humo_17b_q4_k_s
```
