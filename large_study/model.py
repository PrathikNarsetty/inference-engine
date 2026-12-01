"""GPT-2 Large inference. Direct attention entry points make the kernel switch explicit."""
from collections import namedtuple
from contextlib import nullcontext
import torch
import torch.nn.functional as F
from safetensors import safe_open
D,H,L,V,W=1280,20,36,50257,32
Config=namedtuple("Config","batch cache local flash")
CASES={
 "base":Config(False,False,False,False),"batch":Config(True,False,False,False),
 "cache":Config(False,True,False,False),"flash":Config(False,False,False,True),
 "ring":Config(False,True,True,False),"batch_cache":Config(True,True,False,False),
 "batch_ring":Config(True,True,True,False),"all":Config(True,True,True,True),
}
class Model:
 def __init__(self,device):
    self.device=device
    self.dtype=torch.float16 if device=="cuda" else torch.float32
    with safe_open("/opt/gpt2-large.safetensors",framework="pt") as f:
        keys=set(f.keys())
        prefix="" if "wte.weight" in keys else "transformer."
        def get(k): return f.get_tensor(prefix+k).to(device,self.dtype)
        self.token,self.position=get("wte.weight"),get("wpe.weight")
        self.final=[get("ln_f."+s) for s in ("weight","bias")]
        self.blocks=[]
        for i in range(L):
            self.blocks.append([[get(f"h.{i}.{name}.{s}") for s in ("weight","bias")]
              for name in ("ln_1","attn.c_attn","attn.c_proj","ln_2","mlp.c_fc","mlp.c_proj")])
        assert self.token.shape==(V,D) and self.position.shape==(1024,D)
        assert self.blocks[-1][4][0].shape==(D,4*D) and prefix+"h.36.ln_1.weight" not in keys
    self.weights=sum(x.numel() for x in [self.token,self.position,*self.final]+
                     [t for b in self.blocks for pair in b for t in pair])
    assert self.weights==774030080, self.weights
    self.masks={}
    self.prof=None

 def group(self,name):
    return self.prof.span(name) if self.prof else nullcontext()

 def mask(self,m,win):
    key=m,win
    if key not in self.masks:
        ix=torch.arange(m,device=self.device)
        delta=ix[:,None]-ix[None,:]
        self.masks[key]=(delta<0)|((delta>=W) if win else False)
    return self.masks[key]

 def attn(self,q,k,v,flash,local):
    # [batch, head, sequence, head_dim]. A singleton query sees all supplied keys.
    m=q.size(2)
    if flash and self.device=="cuda":
        # Native CUDA FlashAttention supports bottom-right causal and local windows.
        out=torch.ops.aten._flash_attention_forward(q.transpose(1,2),k.transpose(1,2),
            v.transpose(1,2),None,None,m,k.size(2),0.,m>1,False,
            window_size_left=W-1 if local and m>1 else -1,window_size_right=0 if local and m>1 else -1)[0]
        return out.transpose(1,2)
    if flash:
        mask=None
        if local and m>W:
            mask=torch.zeros((m,m),device=self.device,dtype=self.dtype).masked_fill_(self.mask(m,True),-torch.inf)
        return torch.ops.aten._scaled_dot_product_flash_attention_for_cpu(
            q,k,v,0.,m>1 and mask is None,attn_mask=mask)[0]
    # Windowed prefill bounds each query tile's key span. No whole-prompt scores for local mode.
    chunk=W if local else m
    outs=[]
    for lo in range(0,m,chunk):
        hi=min(m,lo+chunk)
        left=max(0,lo-W+1) if local else 0
        right=hi if m>1 else k.size(2)
        score=(q[:,:,lo:hi] @ k[:,:,left:right].transpose(-2,-1)) * 0.125
        if m>1: score.masked_fill_(self.mask(m,local)[lo:hi,left:right],-torch.inf)
        outs.append(score.softmax(-1) @ v[:,:,left:right])
    return outs[0] if len(outs)==1 else torch.cat(outs,2)

 def allocate(self,cap):
    return torch.empty((L,2,1,H,cap,64),device=self.device,dtype=self.dtype)

 def hidden(self,ids,start,cache,conf):
    m=len(ids)
    x=self.token[ids]+self.position[start:start+m]
    for i,(ln1,qkv,proj,ln2,up,down) in enumerate(self.blocks):
        with self.group("qkv_norm"):
            z=F.layer_norm(x,(D,),*ln1)
            a=torch.addmm(qkv[1],z,qkv[0])
            q,k,v=(t.reshape(1,m,H,64).transpose(1,2) for t in a.chunk(3,-1))
        with self.group("kv_update"):
            if cache is not None:
                cap=cache.size(-2)
                first=max(0,m-cap)
                slot=(start+first)%cap
                count=min(m-first,cap-slot)
                for buf,src in ((cache[i,0],k),(cache[i,1],v)):
                    buf[:,:,slot:slot+count].copy_(src[:,:,first:first+count])
                    if first+count<m: buf[:,:,:m-first-count].copy_(src[:,:,first+count:])
                if m==1:
                    k,v=cache[i,0,:,:,:min(start+1,cap)],cache[i,1,:,:,:min(start+1,cap)]
        with self.group("attention"):
            c=self.attn(q,k,v,conf.flash,conf.local).transpose(1,2).reshape(m,D)
        with self.group("output_projection"):
            h=x+torch.addmm(proj[1],c,proj[0])
        with self.group("mlp_norm"):
            z=F.layer_norm(h,(D,),*ln2)
            z=F.gelu(torch.addmm(up[1],z,up[0]),approximate="tanh")
            x=h+torch.addmm(down[1],z,down[0])
    return x

 def logits(self,x):
    return F.linear(F.layer_norm(x,(D,),*self.final),self.token)
