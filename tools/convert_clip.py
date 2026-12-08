import torch, open_clip, sys, time
import litert_torch
name, pre, tag = sys.argv[1], sys.argv[2], sys.argv[3]
model, _, preprocess = open_clip.create_model_and_transforms(name, pretrained=pre); model.eval()
print(preprocess)
class Img(torch.nn.Module):
    def __init__(s): super().__init__(); s.v=model.visual
    def forward(s, x):
        f=s.v(x); return f/f.norm(dim=-1, keepdim=True)
x=torch.randn(1,3,224,224)
t=time.time(); m=litert_torch.convert(Img().eval(), (x,)); m.export(f'clip_{tag}_fp32.tflite'); print('converted', round(time.time()-t,1))
