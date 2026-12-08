import torch, numpy as np, sys, time
import litert_torch as ai_edge_torch
from transformers import SamModel
mid=sys.argv[1]; tag=sys.argv[2]
sam=SamModel.from_pretrained(mid).eval()
print('params enc', sum(p.numel() for p in sam.vision_encoder.parameters())/1e6, 'dec', (sum(p.numel() for p in sam.mask_decoder.parameters())+sum(p.numel() for p in sam.prompt_encoder.parameters()))/1e6)
class Enc(torch.nn.Module):
    def __init__(s): super().__init__(); s.m=sam
    def forward(s, px): return s.m.get_image_embeddings(px)
class Dec(torch.nn.Module):
    """points: [1,N,1,2] in 1024-space (positive clicks); returns best-of-3 low-res mask logits [N,256,256] and iou [N]."""
    def __init__(s):
        super().__init__(); s.m=sam; pe=sam.prompt_encoder
        s.register_buffer('gauss', sam.shared_image_embedding.positional_embedding.detach().clone() if hasattr(sam,'shared_image_embedding') else pe.shared_embedding.positional_embedding.detach().clone())
        s.register_buffer('pos', pe.point_embed[1].weight.detach().clone())          # [1,256]
        s.register_buffer('nap', pe.not_a_point_embed.weight.detach().clone())       # [1,256]
        s.register_buffer('dense', pe.no_mask_embed.weight.detach().clone().reshape(1,-1,1,1).expand(1,-1,64,64).contiguous())
        with torch.no_grad(): s.register_buffer('ipe', sam.get_image_wide_positional_embeddings().detach().clone())
    def forward(s, emb, points):
        N=points.shape[1]
        c=(points+0.5)/1024.0*2.0-1.0                        # [1,N,1,2]
        c=(c[...,0:1]*s.gauss[0]+c[...,1:2]*s.gauss[1])*(2*3.141592653589793)  # [1,N,1,128]
        pt=torch.cat([torch.sin(c),torch.cos(c)],-1)+s.pos   # [1,N,1,256]
        pad=s.nap.reshape(1,1,1,-1).expand(1,N,1,-1)
        sparse=torch.cat([pt,pad],2)                         # [1,N,2,256]
        out=s.m.mask_decoder(image_embeddings=emb, image_positional_embeddings=s.ipe, sparse_prompt_embeddings=sparse, dense_prompt_embeddings=s.dense, multimask_output=True)
        masks, iou = out[0], out[1]          # [1,N,3,256,256], [1,N,3]
        best=iou[0].argmax(-1)
        idx=best.view(N,1,1,1).expand(N,1,256,256)
        m=torch.gather(masks[0], 1, idx)[:,0]
        sc=torch.gather(iou[0], 1, best.view(N,1))[:,0]
        return m, sc
px=torch.randn(1,3,1024,1024)
t=time.time()
with torch.no_grad(): emb=Enc()(px); r=Dec()(emb, torch.rand(1,64,1,2)*1024)
ref=sam(image_embeddings=emb, input_points=torch.tensor([[[[300.,400.]]]]), input_labels=torch.ones(1,1,1,dtype=torch.long), multimask_output=True)
mine=Dec()(emb, torch.tensor([[[[300.,400.]]]]))
k=int(ref.iou_scores[0,0].argmax()); print('match', float((ref.pred_masks[0,0,k]-mine[0][0]).abs().max()), float(ref.iou_scores[0,0,k]), float(mine[1][0]))
print('torch ok', emb.shape, r[0].shape, r[1].shape, round(time.time()-t,1))
t=time.time()
import os
if not os.path.exists(f'sam_{tag}_encoder.tflite'):
    e=ai_edge_torch.convert(Enc().eval(), (px,)); e.export(f'sam_{tag}_encoder.tflite'); print('enc converted', round(time.time()-t,1))
t=time.time()
d=ai_edge_torch.convert(Dec().eval(), (emb, torch.rand(1,1,1,2)*1024)); d.export(f'sam_{tag}_decoder.tflite'); print('dec converted', round(time.time()-t,1))
