# slm.py
import ctypes, numpy as np

FLAG_NONE     = 0
FLAG_RATE120  = 0x20000000  # use if you have the 120 Hz option

class SLM:
    def __init__(self, display_no=1, dll_path=r"dll\x64\SLMFunc.dll"):
        self.dll = ctypes.cdll.LoadLibrary(dll_path)
        self.dno = int(display_no)

    def open(self):
        ret = self.dll.SLM_Disp_Open(ctypes.c_int32(self.dno))
        return ret == 0

    def close(self):
        self.dll.SLM_Disp_Close(ctypes.c_int32(self.dno))

    def push_uint16(self, frame_uint16, flags=FLAG_NONE):
        """frame_uint16 shape (H,W), dtype uint16 in 0..1023."""
        h, w = frame_uint16.shape
        arr = np.ascontiguousarray(frame_uint16, dtype=np.uint16)
        # pointer to HxW short array
        cptr = arr.ctypes.data_as(ctypes.POINTER((ctypes.c_uint16 * w) * h)).contents
        ret = self.dll.SLM_Disp_Data(ctypes.c_int32(self.dno),
                                     ctypes.c_uint16(w),
                                     ctypes.c_uint16(h),
                                     ctypes.c_uint32(flags),
                                     cptr)
        return ret == 0
