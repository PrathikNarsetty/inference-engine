"""GPT-2 Small forward pass using the repository's exported weights."""
import ctypes
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from plan import WINDOW

D, H, L, VOCAB = 768, 12, 12, 50257
ROOT = Path("/work/exports")

def quantize(w):
    # Per output channel, symmetric round-to-nearest on the original FP32 weights.
    scale = w.abs().amax(0).clamp_min(1e-12) / 127
    return (w / scale).round().clamp(-127,127).to(torch.int8).T.contiguous(), scale

class Engine:
    def __init__(self, device, quantized=False, *, tiled_int8_prefill=False):
        self.tiled_int8_prefill = tiled_int8_prefill
        self.device = device
        self.dtype = torch.float16 if device == "cuda" else torch.float32
        self.weight_bytes = 0
        def keep(t):
            self.weight_bytes += t.numel() * t.element_size()
            return t
        def read(name, *dims):
            return torch.from_numpy(np.fromfile(ROOT/(name+".bin"),np.float32).reshape(dims))
        def load(name, *dims):
            return keep(read(name,*dims).to(device,self.dtype))
        self.wte = load("token_embeddings", VOCAB,D)
        self.wpe = load("position_embeddings",1024,D)
        self.final = tuple(load("final_ln_"+p,D) for p in ("weight","bias"))
        self.blocks = []
        for layer in range(L):
            block = {}
            prefix = f"block{layer}_"
            for name in ("ln1","ln2"):
                block[name] = tuple(load(prefix+name+"_"+p,D) for p in ("weight","bias"))
            for name, a, b in (("qkv",D,3*D),("attn_out",D,D),("fc",D,4*D),("mlp_out",4*D,D)):
                w = read(prefix+name+"_weight",a,b)
                bias = load(prefix+name+"_bias",b)
                if quantized and name in ("fc","mlp_out"):
                    qw,scale = quantize(w)
                    block[name] = (keep(qw.to(device)),bias,keep(scale.to(device)))
                else:
                    block[name] = (keep(w.to(device,self.dtype)),bias,None)
            self.blocks.append(block)
        if quantized and device == "cpu":
            self.lib = ctypes.CDLL("/tmp/gpt2study_int8.so")
            self.lib.weight_only.argtypes = [ctypes.c_void_p]*5 + [ctypes.c_int]*4
            self.lib.weight_only.restype = None

    def linear(self,x,params):
        w,b,scale = params
        if scale is None:
            return torch.addmm(b,x,w)
        if self.device == "cuda":
            from int8_cuda import apply
            return apply(x,w,scale,b)
        out = torch.empty((x.shape[0],b.numel()),dtype=x.dtype)
        if self.tiled_int8_prefill and x.shape[0] > 1:
            # Reuse a dequantized panel across every prompt row. Limit scratch
            # to 256 output channels; the persistent weights stay packed.
            for start in range(0, b.numel(), 256):
                panel = slice(start, start + 256)
                weights = w[panel].float().mul_(scale[panel, None])
                torch.addmm(b[panel], x, weights.T, out=out[:, panel])
            return out
        self.lib.weight_only(*(t.data_ptr() for t in (x,w,scale,b,out)),
                             x.shape[0],x.shape[1],b.numel(),torch.get_num_threads())
        return out

    def cache(self,capacity):
        return torch.empty((L,2,1,H,capacity,D//H),device=self.device,dtype=self.dtype)

    def forward(self,ids,start=0,cache=None,window=None,all_logits=False):
        m = ids.numel()
        x = self.wte[ids]+self.wpe[start:start+m]
        for i,blk in enumerate(self.blocks):
            z = F.layer_norm(x,(D,),*blk["ln1"])
            q,k,v = (a.reshape(m,H,D//H).transpose(0,1).unsqueeze(0)
                     for a in self.linear(z,blk["qkv"]).chunk(3,dim=-1))
            if m == 1 and cache is not None:
                cap = cache.shape[-2]
                slot = start % cap
                cache[i,0,:,:,slot:slot+1].copy_(k)
                cache[i,1,:,:,slot:slot+1].copy_(v)
                size = min(start+1,cap)
                # Single-query attention is permutation invariant when K/V share order.
                context = F.scaled_dot_product_attention(q,cache[i,0,:,:,:size],cache[i,1,:,:,:size])
            else:
                assert start == 0
                if window and m > window:
                    # Bound temporary scores to O(W²) per tile, including only
                    # the current query block and its preceding local history.
                    pieces = []
                    for lo in range(0,m,window):
                        hi = min(m,lo+window)
                        left = max(0,lo-window+1)
                        qi = torch.arange(lo,hi,device=self.device)[:,None]
                        kj = torch.arange(left,hi,device=self.device)[None,:]
                        mask = (kj<=qi) & (kj>qi-window)
                        pieces.append(F.scaled_dot_product_attention(q[:,:,lo:hi],k[:,:,left:hi],v[:,:,left:hi],attn_mask=mask))
                    context = torch.cat(pieces,dim=2)
                else:
                    context = F.scaled_dot_product_attention(q,k,v,is_causal=True)
                if cache is not None:
                    cap = cache.shape[-2]
                    begin = max(0,m-cap)
                    slot = begin % cap
                    split = min(m-begin,cap-slot)
                    for dst,src in ((cache[i,0],k),(cache[i,1],v)):
                        dst[:,:,slot:slot+split].copy_(src[:,:,begin:begin+split])
                        if begin+split < m:
                            dst[:,:,:m-begin-split].copy_(src[:,:,begin+split:])
            h = x + self.linear(context.transpose(1,2).reshape(m,D),blk["attn_out"])
            z = self.linear(F.layer_norm(h,(D,),*blk["ln2"]),blk["fc"])
            x = h + self.linear(F.gelu(z,approximate="tanh"),blk["mlp_out"])
        if all_logits is None:
            return
        last = x if all_logits else x[-1:]
        return F.linear(F.layer_norm(last,(D,),*self.final),self.wte)

def generate(model, ids, variant, count, clock):
    n = len(ids)
    seq = torch.empty(n+count,device=model.device,dtype=torch.long)
    seq[:n].copy_(ids)
    win = WINDOW if variant in ("rolling","combined") else None
    cache = None if variant == "uncached" else model.cache(min(win or n+count,n+count))
    if variant == "sequential":
        for i in range(n):
            logits = model.forward(seq[i:i+1],i,cache,all_logits=False if i==n-1 else None)
    else:
        logits = model.forward(seq[:n],cache=cache,window=win)
    seq[n:n+1].copy_(logits.argmax(-1))
    first = clock()
    for step in range(1,count):
        pos = n+step-1
        logits = (model.forward(seq[:pos+1]) if cache is None else
                  model.forward(seq[pos:pos+1],pos,cache,win))
        seq[pos+1:pos+2].copy_(logits.argmax(-1))
    return seq[n:],first,0 if cache is None else cache.numel()*cache.element_size()
