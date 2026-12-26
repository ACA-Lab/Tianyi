"""Run the original Flax PNDM scheduler and RNG on CPU."""

import json
import sys
from multiprocessing.connection import Connection
from pathlib import Path

import huggingface_hub
import jax
import jax.numpy as jnp
import numpy as np


def offline_download(*args, **kwargs):
    raise RuntimeError("The scheduler reads its configuration from the checkpoint")


# Diffusers 0.22 imports this legacy symbol even for local configurations.
huggingface_hub.cached_download = offline_download

from diffusers import FlaxPNDMScheduler  # noqa: E402


def main(fd, config_path):
    connection = Connection(fd)
    scheduler = FlaxPNDMScheduler.from_config(json.loads(Path(config_path).read_text()))
    initial_state = scheduler.create_state()

    @jax.jit
    def advance(state, latents, timestep, prediction, guidance):
        unconditioned, conditioned = jnp.split(prediction, 2, axis=0)
        noise = unconditioned + guidance * (conditioned - unconditioned)
        return scheduler.step(state, noise, timestep, latents).to_tuple()

    with connection:
        while True:
            try:
                action, *args = connection.recv()
            except EOFError:
                break
            if action == "start":
                seed, shape, steps, guidance = args
                latents = jax.random.normal(
                    jax.random.PRNGKey(seed), shape, dtype=jnp.float32
                )
                state = scheduler.set_timesteps(initial_state, steps, shape=shape)
                latents = latents * initial_state.init_noise_sigma
                step = 0
                result = np.asarray(latents), np.asarray(state.timesteps)[:steps]
            elif action == "advance":
                timestep = jnp.asarray(state.timesteps, dtype=jnp.int32)[step]
                latents, state = advance(
                    state,
                    latents,
                    timestep,
                    jnp.asarray(args[0]),
                    jnp.float32(guidance),
                )
                step += 1
                result = np.asarray(latents)
            elif action == "decode":
                result = np.asarray((1 / 0.18215) * latents)
            elif action == "pixels":
                image = (
                    (jnp.asarray(args[0]) / 2 + 0.5).clip(0, 1).transpose(0, 2, 3, 1)
                )
                result = (np.asarray(image[0]) * 255).round().astype(np.uint8)
            else:
                raise ValueError(f"Unknown scheduler operation {action}")
            connection.send(result)


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
