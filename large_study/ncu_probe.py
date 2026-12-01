"""Probe the three CUDA kernel types seen in the GPT-2 Large trace."""
import sys
import torch
kind=sys.argv[1]
if kind=="flash":
    x=torch.ones((1,256,20,64),device="cuda",dtype=torch.float16)
    def op():
        return torch.ops.aten._flash_attention_forward(x,x,x,None,None,256,256,0.,True,False,
                                                       window_size_left=31,window_size_right=0)[0]
else:
    m=256 if kind=="gemm" else 1
    x=torch.randn(m,1280,device="cuda",dtype=torch.float16)
    w=torch.randn(1280,5120,device="cuda",dtype=torch.float16)
    b=torch.zeros(5120,device="cuda",dtype=torch.float16)
    def op():return torch.addmm(b,x,w)
op();torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStart()
op();torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStop()
