"""Minimal CUDA driver-API launcher: precompiled sm_75 cubins, ctypes only.

No torch C++ extension, no nvcc at runtime, no C++ ABI. Kernels are written as
Hand-written PTX (ptx/*.ptx), assembled offline by ptxas to .cubin
and loaded here by name. No CUDA C and no C++ in the kernel path.
"""
import ctypes
import os

_CDLL = None
_FUNCS = {}
_MODULES = {}

CUDA_SUCCESS = 0


def _lib():
    global _CDLL
    if _CDLL is None:
        lib = ctypes.CDLL("libcuda.so.1")
        _decl = [
            ("cuInit", [ctypes.c_uint]),
            ("cuCtxGetCurrent", [ctypes.POINTER(ctypes.c_void_p)]),
            ("cuDevicePrimaryCtxRetain", [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]),
            ("cuModuleLoadData", [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]),
            ("cuModuleGetFunction", [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]),
            ("cuLaunchKernel", [ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                                ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                                ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]),
            ("cuFuncGetAttribute", [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_void_p]),
            ("cuGetErrorString", [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]),
            ("cuCtxSynchronize", []),
            ("cuCtxSetCurrent", [ctypes.c_void_p]),
            ("cuMemAlloc_v2", [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]),
            ("cuMemFree_v2", [ctypes.c_void_p]),
            ("cuMemcpyHtoD_v2", [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]),
            ("cuMemcpyDtoH_v2", [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]),
            ("cuDeviceGet", [ctypes.POINTER(ctypes.c_int), ctypes.c_int]),
            ("cuDeviceGetAttribute", [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]),
        ]
        for name, argtypes in _decl:
            fn = getattr(lib, name)
            fn.argtypes = argtypes
            fn.restype = ctypes.c_int
        _CDLL = lib
    return _CDLL


def _check(rc, what):
    if rc != CUDA_SUCCESS:
        lib = _lib()
        p = ctypes.c_char_p()
        lib.cuGetErrorString(rc, ctypes.byref(p))
        msg = p.value.decode() if p.value else "?"
        raise RuntimeError(f"CUDA driver {what} failed: rc={rc} ({msg})")


def init():
    lib = _lib()
    _check(lib.cuInit(0), "cuInit")
    ctx = ctypes.c_void_p()
    _check(lib.cuCtxGetCurrent(ctypes.byref(ctx)), "cuCtxGetCurrent")
    if not ctx.value:
        dev = ctypes.c_int(0)
        _check(lib.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev), "cuDevicePrimaryCtxRetain")
        _check(lib.cuCtxSetCurrent(ctx), "cuCtxSetCurrent")
    return lib


def cubin_dir():
    for key in ("T4LORA_CUBINS", "T4_CUBINS"):
        env = os.environ.get(key)
        if env:
            return env
    here = os.path.dirname(os.path.abspath(__file__))
    local = os.path.join(here, "cubins")
    if os.path.isdir(local):
        return local
    # repo layout: src/t4lora/ -> ../../build
    return os.path.join(os.path.dirname(os.path.dirname(here)), "build")


def load(name):
    """Load <name>.cubin from the cubin dir; returns module handle."""
    if name in _MODULES:
        return _MODULES[name]
    path = os.path.join(cubin_dir(), name + ".cubin")
    with open(path, "rb") as f:
        data = f.read()
    lib = init()
    buf = ctypes.create_string_buffer(data, len(data))
    mod = ctypes.c_void_p()
    _check(lib.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(buf, ctypes.c_void_p)),
           f"cuModuleLoadData({name})")
    _MODULES[name] = (mod, buf)
    return _MODULES[name]


def function(module, fname):
    key = (fname, id(module))
    if key in _FUNCS:
        return _FUNCS[key]
    lib = _lib()
    fn = ctypes.c_void_p()
    _check(lib.cuModuleGetFunction(ctypes.byref(fn), module[0], fname.encode()),
           f"cuModuleGetFunction({fname})")
    _FUNCS[key] = fn
    return fn


def launch(fn, grid, block, args, smem=0, stream=0):
    """args: list of ctypes objects (c_void_p for tensors, c_int/c_float scalars)."""
    assert len(grid) == 3 and len(block) == 3
    lib = _lib()
    n = len(args)
    holders = (ctypes.c_void_p * n)(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args])
    rc = lib.cuLaunchKernel(fn, grid[0], grid[1], grid[2], block[0], block[1], block[2],
                            smem, ctypes.c_void_p(stream), holders, None)
    _check(rc, "cuLaunchKernel")


def sync():
    _check(_lib().cuCtxSynchronize(), "cuCtxSynchronize")


def ptr(tensor):
    return ctypes.c_void_p(tensor.data_ptr())


class Buffer:
    """Device buffer for the torch-free path (numpy <-> GPU)."""

    def __init__(self, nbytes, shape=None, dtype=None):
        lib = init()
        p = ctypes.c_void_p()
        _check(lib.cuMemAlloc_v2(ctypes.byref(p), nbytes), "cuMemAlloc")
        self.ptr = p
        self.nbytes = nbytes
        self.shape = shape
        self.dtype = dtype

    @classmethod
    def like(cls, arr):
        return cls(arr.nbytes, arr.shape, arr.dtype)

    def from_np(self, arr):
        assert arr.nbytes <= self.nbytes
        _check(_lib().cuMemcpyHtoD_v2(self.ptr, ctypes.c_void_p(arr.ctypes.data), arr.nbytes),
               "cuMemcpyHtoD")

    def to_np(self, arr):
        assert arr.nbytes <= self.nbytes
        _check(_lib().cuMemcpyDtoH_v2(ctypes.c_void_p(arr.ctypes.data), self.ptr, arr.nbytes),
               "cuMemcpyDtoH")

    def arg(self):
        return self.ptr

    def free(self):
        if self.ptr:
            _lib().cuMemFree_v2(self.ptr)
            self.ptr = ctypes.c_void_p()
