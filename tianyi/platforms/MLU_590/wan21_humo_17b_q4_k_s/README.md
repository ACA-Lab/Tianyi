# Wan2.1 HuMo 17B Q4_K_S on MLU590

[HuMo](https://huggingface.co/VeryAladeen/Wan2_1-HuMo_17B-GGUF) animates a person in a reference photo. This workflow uses the photo and caption with zero audio features. The launcher downloads the Q4_K_S checkpoint, UMT5 encoder and Wan VAE from the [Hugging Face revisions used on A100](../../../models/wan21_humo_17b_q4_k_s/config.json).

## Inference

Example input · [person.jpg](../../../models/wan21_humo_17b_q4_k_s/person.jpg)

```bash
bash tianyi/platforms/MLU_590/wan21_humo_17b_q4_k_s/run.sh \
  --image /workspace/tianyi/models/wan21_humo_17b_q4_k_s/person.jpg \
  --prompt 'A person looks toward the camera.' \
  --seed 42 --output /outputs/walk.mp4
```

The shared graph runs 50 Euler steps with the simple schedule, CFG 7 and shift 5. It writes 33 frames at 832 × 480 and 25 fps.

## COCO person evaluation

```bash
python3 evaluation/humo_coco_person_vbench/evaluate_MLU590.py --model wan21_humo_17b_q4_k_s
```

The evaluator downloads 15 COCO val2014 images and generates one clip per caption with seeds 42–56. It averages nine VBench I2V dimensions. COCO has no camera-motion labels, so both platforms exclude that dimension.
