"""Choose Mesa explicitly for CPU-only development experiments."""

import ctypes
from functools import partial
import os


def select_software_renderer():
    if os.environ.get("LIBGL_ALWAYS_SOFTWARE") != "1" or os.environ.get("MUJOCO_GL") != "egl":
        return
    from mujoco.egl import EGL

    # MuJoCo queries only ten devices by default. Mesa can follow ten physical GPUs.
    devices = EGL.eglQueryDevicesEXT(max_devices=64)
    query = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int)(
        EGL.eglGetProcAddress(b"eglQueryDeviceStringEXT")
    )
    for index, device in enumerate(devices):
        if b"EGL_MESA_device_software" in (query(device, EGL.EGL_EXTENSIONS) or b""):
            os.environ["MUJOCO_EGL_DEVICE_ID"] = str(index)
            EGL.eglQueryDevicesEXT = partial(EGL.eglQueryDevicesEXT, max_devices=64)
            return
    raise RuntimeError("Mesa software renderer unavailable")
