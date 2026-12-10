# PSI-0.5

The launcher downloads the pinned checkpoint and three codecs from Hugging Face. The archived single-A100 run used the author's five camera steps with BF16 prediction, RGB top-p 0.9, top-k 1000 and 32 sequential patches. Each video contains the 512 × 512 input and five generated frames at 5 fps. [Publisher model and code](https://huggingface.co/StanfordNeuroAILab/psi0_5/tree/a2e2408f984ab4a250c6154a9e633595e4062617)

Example input · [castle.jpg](castle.jpg)

```bash
bash tianyi/models/psi_05/run.sh --image /workspace/tianyi/models/psi_05/castle.jpg --output /outputs/psi.mp4
python3 -m evaluation.vbench_i2v.evaluate --model psi_05
```

The archived VBench I2V score was **0.7342647592581614** over 15 pairs. The prediction uses the image and camera trajectory. The benchmark captions are used by the scorer. [VBench I2V](../../../evaluation/vbench_i2v/README.md)
