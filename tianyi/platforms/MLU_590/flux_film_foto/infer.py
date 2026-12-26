"""Generate a FLUX Film Foto image on MLU590."""

from types import MethodType

from tianyi.platforms.MLU_590.flux_lora_rms_norm import load_with_cpu_rope, run


def euler_step(self, model_output, timestep, sample, *, return_dict=True):
    from diffusers.schedulers.scheduling_flow_match_euler_discrete import (
        FlowMatchEulerDiscreteSchedulerOutput,
    )

    if self.step_index is None:
        self._init_step_index(timestep)
    index = self.step_index
    # Match CUDA scalar promotion without rounding the FP32 sigma schedule.
    dt = (self.sigmas[index + 1] - self.sigmas[index]).to(model_output.dtype)
    previous = (sample.float() + dt * model_output).to(model_output.dtype)
    self._step_index += 1
    if not return_dict:
        return (previous,)
    return FlowMatchEulerDiscreteSchedulerOutput(prev_sample=previous)


def load_pipeline(config):
    pipe = load_with_cpu_rope(config)
    pipe.scheduler.step = MethodType(euler_step, pipe.scheduler)
    return pipe


if __name__ == "__main__":
    run("flux_film_foto", __doc__, load_pipeline)
