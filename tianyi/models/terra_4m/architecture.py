"""Terra inference architecture from novaia/ntg (Apache-2.0).

The training and DALI data loader are omitted. Source revision d103febb7a4ed6d11df3e80265439a213f341d88.
"""

import math
from typing import Any, Callable, List

import jax
from flax import linen as nn
from jax import numpy as jnp


class SinusoidalEmbedding(nn.Module):
    embedding_dim: int
    embedding_max_frequency: float
    embedding_min_frequency: float = 1.0
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x):
        frequencies = jnp.exp(
            jnp.linspace(
                jnp.log(self.embedding_min_frequency),
                jnp.log(self.embedding_max_frequency),
                self.embedding_dim // 2,
                dtype=self.dtype,
            )
        )
        angular_speeds = 2.0 * math.pi * frequencies
        embeddings = jnp.concatenate(
            [jnp.sin(angular_speeds * x), jnp.cos(angular_speeds * x)],
            axis=-1,
            dtype=self.dtype,
        )
        return embeddings


class ResidualBlock(nn.Module):
    num_features: int
    num_groups: int
    kernel_size: int
    activation_fn: Callable
    dtype: Any = jnp.float32
    param_dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x):
        input_features = x.shape[-1]
        if input_features == self.num_features:
            residual = x
        else:
            residual = nn.Conv(
                self.num_features,
                kernel_size=(1, 1),
                dtype=self.dtype,
                param_dtype=self.param_dtype,
            )(x)
        x = nn.Conv(
            self.num_features,
            kernel_size=(self.kernel_size, self.kernel_size),
            dtype=self.dtype,
            param_dtype=self.param_dtype,
        )(x)
        x = nn.GroupNorm(
            self.num_groups, dtype=self.dtype, param_dtype=self.param_dtype
        )(x)
        x = self.activation_fn(x)
        x = nn.Conv(
            self.num_features,
            kernel_size=(self.kernel_size, self.kernel_size),
            dtype=self.dtype,
            param_dtype=self.param_dtype,
        )(x)
        x = self.activation_fn(x)
        x = x + residual
        return x


class DownBlock(nn.Module):
    num_features: int
    num_groups: int
    block_depth: int
    kernel_size: int
    activation_fn: Callable
    dtype: Any = jnp.float32
    param_dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x, skips):
        for _ in range(self.block_depth):
            x = ResidualBlock(
                num_features=self.num_features,
                num_groups=self.num_groups,
                kernel_size=self.kernel_size,
                activation_fn=self.activation_fn,
                dtype=self.dtype,
                param_dtype=self.param_dtype,
            )(x)
            skips.append(x)
        x = nn.max_pool(x, window_shape=(2, 2), strides=(2, 2))
        return x, skips


class UpBlock(nn.Module):
    num_features: int
    num_groups: int
    block_depth: int
    kernel_size: int
    activation_fn: Callable
    dtype: Any = jnp.float32
    param_dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x, skips):
        upsample_shape = (x.shape[0], x.shape[1] * 2, x.shape[2] * 2, x.shape[3])
        x = jax.image.resize(x, upsample_shape, method="bilinear")

        for _ in range(self.block_depth):
            x = jnp.concatenate([x, skips.pop()], axis=-1)
            x = ResidualBlock(
                num_features=self.num_features,
                num_groups=self.num_groups,
                kernel_size=self.kernel_size,
                activation_fn=self.activation_fn,
                dtype=self.dtype,
                param_dtype=self.param_dtype,
            )(x)
        return x, skips


class Terra(nn.Module):
    embedding_dim: int
    embedding_max_frequency: float
    num_features: List[int]
    num_groups: List[int]
    kernel_size: int
    block_depth: int
    output_channels: int
    activation_fn: Callable
    dtype: Any = jnp.float32
    param_dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x, diffusion_time):
        time_emb = SinusoidalEmbedding(
            embedding_dim=self.embedding_dim,
            embedding_max_frequency=self.embedding_max_frequency,
            dtype=self.dtype,
        )(diffusion_time)
        time_emb = jax.image.resize(
            time_emb, shape=(*x.shape[0:3], 1), method="nearest"
        )
        x = jnp.concatenate([x, time_emb], axis=-1)

        skips = []
        block_params = list(zip(self.num_features, self.num_groups))[:-1]
        for features, groups in block_params:
            x, skips = DownBlock(
                num_features=features,
                num_groups=groups,
                block_depth=self.block_depth,
                kernel_size=self.kernel_size,
                activation_fn=self.activation_fn,
                dtype=self.dtype,
                param_dtype=self.param_dtype,
            )(x, skips)
        for _ in range(self.block_depth):
            x = ResidualBlock(
                num_features=self.num_features[-1],
                num_groups=self.num_groups[-1],
                kernel_size=self.kernel_size,
                activation_fn=self.activation_fn,
                dtype=self.dtype,
                param_dtype=self.param_dtype,
            )(x)
        for features, groups in list(reversed(block_params)):
            x, skips = UpBlock(
                num_features=features,
                num_groups=groups,
                block_depth=self.block_depth,
                kernel_size=self.kernel_size,
                activation_fn=self.activation_fn,
                dtype=self.dtype,
                param_dtype=self.param_dtype,
            )(x, skips)

        x = nn.Conv(
            self.output_channels,
            kernel_size=(1, 1),
            dtype=jnp.float32,
            param_dtype=jnp.float32,
        )(x)
        return x


def diffusion_schedule(diffusion_times, min_signal_rate, max_signal_rate):
    start_angle = jnp.arccos(max_signal_rate)
    end_angle = jnp.arccos(min_signal_rate)
    diffusion_angles = start_angle + diffusion_times * (end_angle - start_angle)

    signal_rates = jnp.cos(diffusion_angles)
    noise_rates = jnp.sin(diffusion_angles)
    return noise_rates, signal_rates
