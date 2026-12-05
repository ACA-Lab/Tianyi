# AnimeGamer

The A100 run used the published Qiqi MLLM in BF16 and the SAT video decoder in FP16 on one GPU. The decoder used 50 steps and produced 17 frames at 720 × 480 and 8 fps. The launcher downloads the two Qiqi checkpoints from Hugging Face and the matching Mistral, T5, OpenCLIP and CogVideoX VAE files from ModelScope. [AnimeGamer release](https://huggingface.co/TencentARC/AnimeGamer) · [Upstream license](https://github.com/TencentARC/AnimeGamer/blob/5971114910913cdb5837418dc42aacccbb408a6d/License.txt)

```bash
bash tianyi/models/animegamer/run.sh --prompt 'A person walks beside a river' --seed 42 --output /outputs/animegamer.mp4
```

The archived first-turn evaluation covered all 15 prompts in Tianyi's stratified VBench T2V subset. Its 16-dimension macro mean was **0.456929**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```bash
python3 evaluation/vbench_t2v/evaluate.py --model animegamer
```
