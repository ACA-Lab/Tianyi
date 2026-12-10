# Wan2.1 HuMo 17B Q4_K_S

Example input · [person.jpg](person.jpg)

```sh
tianyi/models/wan21_humo_17b_q4_k_s/run.sh --image /workspace/tianyi/models/wan21_humo_17b_q4_k_s/person.jpg --prompt "A person looks toward the camera." --output /outputs/clip.mp4
python3 -m evaluation.humo_coco_person_vbench.evaluate
```

This image-conditioned graph uses zero audio features for the generated frames and one reference latent. The single-A100 run generated 33 frames per clip at 832 × 480 and 25 fps, using 50 Euler steps and CFG 7.

The 15 COCO person and caption pairs scored **0.8315885318139329** across nine VBench I2V dimensions. The COCO fixtures have no camera-motion annotations. [GGUF checkpoint](https://huggingface.co/VeryAladeen/Wan2_1-HuMo_17B-GGUF/tree/7c059bd107e75891d472ca86f59ade13b5004bc2) · [COCO 2014](https://cocodataset.org/#download)
