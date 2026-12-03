# NOVA D48W1024 OSP480

NOVA uses a Phi text encoder and a D48W1024 autoregressive transformer. The recorded video configuration samples nine latent frames with 128 autoregressive steps, 100 diffusion steps and guidance 5. [Checkpoint](https://huggingface.co/BAAI/nova-d48w1024-osp480/tree/1e66007b8ad15409cb2094950d1c99173a533099) · [NOVA pipeline](https://github.com/baaivision/URSA/tree/68ed282b0ed788cf02d0cc615ef2a8b96c855dba)

```sh
bash tianyi/models/nova_d48w1024_osp480/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/nova_d48w1024_osp480/sample.mp4
```

Run `M000189-t2v-78` produced 33 frames per prompt at 768 × 480 and 12 fps on one A100 in FP16. All 15 clips decoded. The mean across the 16 VBench dimensions was **0.650439**. [Evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model nova_d48w1024_osp480
```
