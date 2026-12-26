"""Run GeoQuery’s SoftSplat kernels on the current MACA stream."""

import ctypes as C
import re
from functools import lru_cache

import numpy as np

NATIVE = "/opt/maca/lib/libmcruntime.so"
KERNEL_POINTERS = {"softsplat_out": 3, "softsplat_ingrad": 5, "softsplat_flowgrad": 5}
int32 = np.int32
float32 = np.float32


class cuda:
    @staticmethod
    def get_cuda_path():
        return "/opt/maca"


def memoize(*, for_each_device):
    if for_each_device is not True:
        raise ValueError("SoftSplat requests a per-device kernel cache")
    # The GeoQuery worker sees one device.
    return lru_cache(maxsize=None)


@lru_cache(maxsize=1)
def runtime():
    lib = C.CDLL(NATIVE)
    buf = C.POINTER(C.c_void_p)
    strings = C.POINTER(C.c_char_p)
    definitions = {
        "mcrtcCreateProgram": (buf, C.c_char_p, C.c_char_p, C.c_int, strings, strings),
        "mcrtcCompileProgram": (C.c_void_p, C.c_int, strings),
        "mcrtcGetProgramLogSize": (C.c_void_p, C.POINTER(C.c_size_t)),
        "mcrtcGetProgramLog": (C.c_void_p, C.c_void_p),
        "mcrtcGetBitcodeSize": (C.c_void_p, C.POINTER(C.c_size_t)),
        "mcrtcGetBitcode": (C.c_void_p, C.c_void_p),
        "mcrtcDestroyProgram": (buf,),
        "mcModuleLoadData": (buf, C.c_void_p),
        "mcModuleGetFunction": (buf, C.c_void_p, C.c_char_p),
        "mcModuleLaunchKernel": (C.c_void_p, *([C.c_uint] * 7), C.c_void_p, buf, buf),
    }
    for name, sig in definitions.items():
        fn = getattr(lib, name)
        fn.argtypes = sig
        fn.restype = C.c_int
    return lib


def ok(status, stage):
    if status != 0:
        raise RuntimeError(f"MACA {stage} failed with status {status}")


def bitcode(source, name, options):
    if name not in KERNEL_POINTERS or not re.search(
        r"\bvoid\s+__launch_bounds__\(512\)\s+" + name + r"\s*\(", source
    ):
        raise ValueError("unexpected SoftSplat kernel symbol")
    if options != ("-I /opt/maca", "-I /opt/maca/include"):
        raise ValueError("unexpected SoftSplat compiler includes")
    lib = runtime()
    program = C.c_void_p()
    ok(
        lib.mcrtcCreateProgram(
            C.byref(program), source.encode(), (name + ".maca").encode(), 0, None, None
        ),
        "program creation",
    )
    try:
        flags = (C.c_char_p * len(options))(
            *(item.replace("-I ", "--include-path=", 1).encode() for item in options)
        )
        result = lib.mcrtcCompileProgram(program, len(flags), flags)
        if result:
            size = C.c_size_t()
            ok(lib.mcrtcGetProgramLogSize(program, C.byref(size)), "compiler log size")
            log = C.create_string_buffer(max(size.value, 1))
            ok(lib.mcrtcGetProgramLog(program, log), "compiler log")
            raise RuntimeError(
                f"GeoQuery SoftSplat {name} failed to compile: {log.value.decode(errors='replace')}"
            )
        size = C.c_size_t()
        ok(lib.mcrtcGetBitcodeSize(program, C.byref(size)), "bitcode size")
        if not size.value:
            raise RuntimeError("MACA generated empty bitcode")
        binary = C.create_string_buffer(size.value)
        ok(lib.mcrtcGetBitcode(program, binary), "bitcode extraction")
        return binary
    finally:
        ok(lib.mcrtcDestroyProgram(C.byref(program)), "program destruction")


@lru_cache(maxsize=None)
def RawKernel(source, name, options):
    binary = bitcode(source, name, options)
    lib = runtime()
    module = C.c_void_p()
    fn = C.c_void_p()
    ok(lib.mcModuleLoadData(C.byref(module), binary), "SoftSplat module load")
    ok(
        lib.mcModuleGetFunction(C.byref(fn), module, name.encode()),
        "SoftSplat symbol load",
    )
    pointer_count = KERNEL_POINTERS[name]

    class PackedArgs(C.Structure):
        _fields_ = [("size", C.c_int32)] + [
            (f"dev{i}", C.c_void_p) for i in range(pointer_count)
        ]

    def launch(*, grid, block, args, stream):
        if (
            len(grid) != 3
            or block != (512, 1, 1)
            or len(args) != 1 + pointer_count
            or not isinstance(args[0], np.int32)
        ):
            raise ValueError("unexpected SoftSplat launch ABI")
        if any(
            arg is not None and (type(arg) is not int or arg <= 0) for arg in args[1:]
        ):
            raise ValueError("invalid archived SoftSplat device pointer argument")
        parameters = PackedArgs(int(args[0]), *args[1:])
        size = C.c_size_t(C.sizeof(parameters))
        extra = (C.c_void_p * 5)(1, C.addressof(parameters), 2, C.addressof(size), None)
        ok(
            lib.mcModuleLaunchKernel(fn, *grid, *block, 0, stream.ptr, None, extra),
            "SoftSplat original stream launch",
        )

    return launch
