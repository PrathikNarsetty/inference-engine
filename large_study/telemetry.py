"""NVML device readings and sampled process RSS, outside the latency trials."""
import ctypes as C
import os,resource,statistics,threading,time
from pathlib import Path
import psutil
class Util(C.Structure):
    _fields_=[("gpu",C.c_uint),("memory",C.c_uint)]
class Mem(C.Structure):
    _fields_=[("total",C.c_ulonglong),("free",C.c_ulonglong),("used",C.c_ulonglong)]
class Monitor:
 def __init__(self,gpu):
    self.gpu=gpu
    self.samples=[]
    self.proc=psutil.Process()
    self.done=threading.Event()
    if gpu:
        self.lib=C.CDLL("libnvidia-ml.so.1")
        assert self.lib.nvmlInit_v2()==0
        self.handle=C.c_void_p()
        assert self.lib.nvmlDeviceGetHandleByIndex_v2(0,C.byref(self.handle))==0
 def read(self):
    row={"t":time.monotonic(),"rss_mib":self.proc.memory_info().rss/2**20}
    if self.gpu:
        util=Util();mem=Mem()
        if self.lib.nvmlDeviceGetUtilizationRates(self.handle,C.byref(util))==0:
            row.update(gpu_util_pct=util.gpu,memory_busy_pct=util.memory)
        if self.lib.nvmlDeviceGetMemoryInfo(self.handle,C.byref(mem))==0:
            row["vram_used_mib"]=mem.used/2**20
        for name,fn,args,div in [
            ("power_w","nvmlDeviceGetPowerUsage",[],1000),("sm_clock_mhz","nvmlDeviceGetClockInfo",[1],1),
            ("mem_clock_mhz","nvmlDeviceGetClockInfo",[2],1),("temp_c","nvmlDeviceGetTemperature",[0],1)]:
            val=C.c_uint()
            if getattr(self.lib,fn)(self.handle,*args,C.byref(val))==0: row[name]=val.value/div
    return row
 def __enter__(self):
    self.samples.append(self.read())
    def loop():
        while not self.done.wait(.05): self.samples.append(self.read())
    self.thread=threading.Thread(target=loop,daemon=True);self.thread.start()
    return self
 def __exit__(self,*args):
    self.done.set();self.thread.join()
    self.samples.append(self.read())
    if self.gpu: self.lib.nvmlShutdown()
def pressure():
    for p in ["/sys/fs/cgroup/memory.pressure","/proc/pressure/memory"]:
        try: return p,int(Path(p).read_text().splitlines()[0].split("total=")[-1])
        except (OSError,ValueError,IndexError): pass
    return None,None
