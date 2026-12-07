#!/usr/bin/env python3
"""Detect the local GPU arch as sm_XY without torch. Prints e.g. sm_75."""
import ctypes
import subprocess

# CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR / _MINOR
CC_MAJOR, CC_MINOR = 75, 76


def from_smi():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10)
        cc = out.stdout.strip().splitlines()[0].strip()  # "7.5"
        return "sm_" + cc.replace(".", "")
    except Exception:
        return None


def from_driver():
    try:
        lib = ctypes.CDLL("libcuda.so.1")
        if lib.cuInit(0) != 0:
            return None
        dev = ctypes.c_int()
        if lib.cuDeviceGet(ctypes.byref(dev), 0) != 0:
            return None
        major, minor = ctypes.c_int(), ctypes.c_int()
        lib.cuDeviceGetAttribute(ctypes.byref(major), CC_MAJOR, dev)
        lib.cuDeviceGetAttribute(ctypes.byref(minor), CC_MINOR, dev)
        if major.value == 0:
            return None
        return f"sm_{major.value}{minor.value}"
    except Exception:
        return None


if __name__ == "__main__":
    print(from_smi() or from_driver() or "sm_75")
