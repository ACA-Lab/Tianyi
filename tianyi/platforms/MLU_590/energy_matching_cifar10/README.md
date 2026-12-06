# Energy Matching CIFAR-10 on MLU590

Energy Matching generates CIFAR-10 images with an unconditional Heun sampler.

~~~sh
tianyi/platforms/MLU_590/energy_matching_cifar10/run.sh \
  --output-dir /outputs/cifar10
python3 evaluation/cifar10_distribution/evaluate_MLU590.py --model energy_matching_cifar10
~~~

The evaluation compares generated images with the CIFAR-10 test split using distribution metrics. It defaults to MLU cards 0–3. Pass `--cards` to select the devices.
