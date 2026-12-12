# SANA-WM Bidirectional on MetaX C500

[SANA-WM](https://github.com/NVlabs/Sana) turns a still image and a prompt
into a short video following the author's demo camera path. It uses the
[A100 settings](../../../models/sana_wm/config.json) for 60 sampling steps
at CFG 5. Both stages sample in BF16. The LTX-2 refiner stores its weights
in FP8 and produces eight frames at 1280 × 704 and 16 fps.

## Inference

Use the [shared C500 image](../whitebox_cartoonizer/README.md) and put
`source.jpg` in `outputs/`. The launcher downloads
[SANA-WM and its refiner](https://huggingface.co/Efficient-Large-Model/SANA-WM_bidirectional)
from Hugging Face and [Gemma 2](https://modelscope.cn/models/LLM-Research/gemma-2-2b-it)
from ModelScope. Gemma 2 encodes the prompt on CPU in BF16.

```sh
bash tianyi/platforms/MUXI_C500/sana_wm/run.sh \
  --image /outputs/source.jpg --prompt 'The camera moves past a parked car' \
  --seed 42 --output /outputs/sana-wm.mp4
```

## Evaluation

The [VBench I2V evaluator](../../../../evaluation/vbench_i2v/README.md)
downloads the 15 reference images, generates one clip per prompt with
seeds 42 through 56 and scores the refined clips on CPU. The refiner uses
its default seed of 42 for every clip.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model sana_wm
```
