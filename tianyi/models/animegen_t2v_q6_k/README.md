# AnimeGen T2V Q6_K

The high- and low-noise GGUF experts each run four Euler steps with guidance 1 and shift 3. The Lightning adapters use strengths 2 and 1 respectively. The second stage continues the first stage’s latent with noise injection disabled. [AnimeGen experts](https://huggingface.co/NullpoLab/AnimeGen-T2V-GGUF/tree/a52bc8ff11983dec650fc8138778e788917e76dc) · [Lightning adapters](https://huggingface.co/lightx2v/Wan2.2-Lightning/tree/18bccf8884ec0a078eed79785eb4ef13ea16ce1e)

```sh
bash tianyi/models/animegen_t2v_q6_k/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/animegen_t2v_q6_k/sample.mp4
```

Run `M001387-t2v-01` generated 81 frames per prompt at 832 × 480 and 16 fps on one A100. ComfyUI saved the animated WebP at quality 95, then the evaluator’s H.264 conversion produced the 15 scored clips. All clips decoded. The mean across 16 VBench dimensions was **0.703872**. [Evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model animegen_t2v_q6_k
```
