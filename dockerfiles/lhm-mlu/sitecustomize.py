"""Restore the Python APIs used by the legacy Chumpy package."""

import inspect
from collections import namedtuple

if not hasattr(inspect, "getargspec"):
    ArgSpec = namedtuple("ArgSpec", "args varargs keywords defaults")

    def getargspec(function):
        spec = inspect.getfullargspec(function)
        if spec.kwonlyargs or spec.annotations:
            raise ValueError("Function has keyword-only arguments or annotations")
        return ArgSpec(spec.args, spec.varargs, spec.varkw, spec.defaults)

    inspect.getargspec = getargspec
