# Reloc3r-512

Reloc3r estimates the transform from the second camera to the first. The A100 run used FP32 inference with TF32 enabled and the author's PyTorch RoPE implementation. [Author code](https://github.com/ffrivera0/reloc3r/tree/761fac648e9c21fd7dcda01ab2ccd4fc20058102) · [CroCo](https://github.com/naver/croco/tree/d7de0705845239092414480bd829228723bf20de) · [Weights](https://huggingface.co/siyan824/reloc3r-512/tree/55014aae1798ec830df51d7d2cd47c41f4388187)

Example inputs · [kitchen-00.jpg](kitchen-00.jpg) · [kitchen-08.jpg](kitchen-08.jpg)

```bash
bash tianyi/models/reloc3r_512/run.sh --images /workspace/tianyi/models/reloc3r_512/kitchen-00.jpg /workspace/tianyi/models/reloc3r_512/kitchen-08.jpg \
    --output /outputs/poses.npz
python3 evaluation/co3d_reloc3r/evaluate.py --model reloc3r_512
```

The archived AUC@20 is **0.8342201524972915**. Evaluation uses the first 25 scenes in Tianyi's frozen CO3D test selection and all 28 unordered pairs per scene. Each scene contributes equally to the score. [CO3D data export](https://huggingface.co/datasets/Caesarrr/co3d_parquet/tree/387c4361b46213888fc97a48d97d77bdbe5373e9)

Reloc3r and CroCo are distributed under CC BY-NC-SA 4.0. [Reloc3r license](https://github.com/ffrivera0/reloc3r/blob/761fac648e9c21fd7dcda01ab2ccd4fc20058102/LICENSE) · [CroCo license](https://github.com/naver/croco/blob/d7de0705845239092414480bd829228723bf20de/LICENSE)
