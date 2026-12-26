# Tune-A-Video Mo-Di Bear Guitar on MLU590

[Mo-Di Bear Guitar](https://huggingface.co/Tune-A-Video-library/mo-di-bear-guitar/tree/57f894eeae3a18a86958bfd34f7f5038e5e53231) is a Tune-A-Video checkpoint for short text-guided clips. It generates eight 512 × 512 frames at 8 fps. Both platforms use the original CLIP tokenizer, FP16 weights, 50 PNDM steps and guidance 7.5.

## Inference

Prepare the [shared A100 tables](../chronoedit_14b/README.md#inference) once for the initial noise. The runner downloads the checkpoint from Hugging Face.

```sh
bash tianyi/platforms/MLU_590/tuneavideo_bear_guitar/run.sh --prompt 'a bear playing the guitar' --seed 42 --output /outputs/tuneavideo_bear_guitar/sample.mp4
```

## Evaluation

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model tuneavideo_bear_guitar
```

The MLU generates 15 clips with seeds 42 through 56. VBench scores them on CPU. The 16-dimension mean was 0.662039 on MLU590 and 0.677344 on A100.
