"""Weight-only INT8 kernels. Load packed weights and dequantize inside each tile."""
import torch
import triton
import triton.language as tl

@triton.jit
def _mv(x, w, scales, bias, out, K: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr):
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    xv = tl.load(x + k, k < K, 0).to(tl.float32)
    wi = tl.load(w + n[:, None] * K + k[None, :], k[None, :] < K, 0).to(tl.float32)
    val = tl.sum(wi * xv[None, :], axis=1)
    tl.store(out + n, val * tl.load(scales + n) + tl.load(bias + n))

@triton.jit
def _mm(x,w,scales,bias,out,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,
        BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    m = tl.program_id(0) * BM + tl.arange(0,BM)
    n = tl.program_id(1) * BN + tl.arange(0,BN)
    k = tl.arange(0,BK)
    acc = tl.full((BM,BN),0,tl.float32)
    for tile in range(K // BK):
        ids = tile * BK + k
        a = tl.load(x + m[:,None]*K + ids[None,:],m[:,None]<M,0)
        b = tl.load(w + n[None,:]*K + ids[:,None]).to(tl.float16)
        acc += tl.dot(a,b)
    result = acc * tl.load(scales+n)[None,:] + tl.load(bias+n)[None,:]
    tl.store(out+m[:,None]*N+n[None,:],result,m[:,None]<M)

def apply(x, w, scales, bias):
    m,k = x.shape
    n = w.shape[0]
    out = torch.empty((m,n),dtype=x.dtype,device=x.device)
    if m == 1:
        _mv[(n//4,)](x,w,scales,bias,out,k,triton.next_power_of_2(k),4)
    else:
        _mm[(triton.cdiv(m,16),n//64)](x,w,scales,bias,out,m,n,k,16,64,32)
    return out
