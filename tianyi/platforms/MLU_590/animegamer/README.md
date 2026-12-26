# AnimeGamer on MLU590

[AnimeGamer](https://huggingface.co/TencentARC/AnimeGamer) turns a first-turn
instruction into a 17-frame clip. The Qiqi language model runs in BF16. The
SAT decoder runs 50 steps in FP16 and saves a 720 × 480 MP4 at 8 fps.

## Inference

The first run downloads Qiqi from Hugging Face and Mistral, T5, OpenCLIP
and the VAE from [pinned ModelScope revisions](config.json). Use the shared
`$HF_HOME/tianyi/a100-sincos` cache for decoder noise. To create it once, run
`python3 -m scripts.build_mlu590_sincos` on an A100 with CUDA 12.4 and copy
the resulting directory to the MLU host.

```bash
bash tianyi/platforms/MLU_590/animegamer/run.sh --prompt 'A person walks beside a river' \
    --seed 42 --output /outputs/animegamer.mp4
```

## Evaluation

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model animegamer
```

[VBench](../../../../evaluation/vbench_t2v) uses 15 first-turn prompts and
passes seeds 42–56 to the decoder. SAT then resets its internal generator to
1234 during model initialization on both platforms. The CPU scorer reports
the mean of the 16 dimensions.
