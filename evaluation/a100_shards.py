"""Run disjoint sample ranges on individual devices."""

import subprocess
from concurrent.futures import ThreadPoolExecutor


def run_shards(runner, env, count, *, interleaved=False, device_key="GPU_ID"):
    devices = env.get(device_key, "0").split(",")
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        jobs = []
        for index, device in enumerate(devices):
            if interleaved:
                start = index
                samples = len(range(index, count, len(devices)))
                extra = ["--stride", str(len(devices))]
            else:
                start = count * index // len(devices)
                samples = count * (index + 1) // len(devices) - start
                extra = []
            jobs.append(
                pool.submit(
                    subprocess.run,
                    [
                        runner,
                        "--start",
                        str(start),
                        "--count",
                        str(samples),
                        "--output-dir",
                        "/outputs/generated",
                        *extra,
                    ],
                    env={**env, device_key: device},
                    check=True,
                )
            )
        for job in jobs:
            job.result()
