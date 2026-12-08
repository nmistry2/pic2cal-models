"""Reference for the phone: SlimSAM segments -> CLIP food gate + label -> USDA nutrition.
Mirrors PlateScanner.kt step by step (plain numpy, TFLite models)."""
import numpy as np, sys, time
from PIL import Image, ImageFilter
from ai_edge_litert.interpreter import Interpreter
ENC,DEC,CLIP,TEXT,VOCAB=sys.argv[1:6]; IMG=sys.argv[6]
def interp(p):
    it=Interpreter(p, num_threads=2); it.allocate_tensors(); return it
enc,dec,clip=interp(ENC),interp(DEC),interp(CLIP)
E=np.fromfile(TEXT,dtype=np.float16).astype(np.float32).reshape(-1,512)
rows=[l.rstrip('\n').split('\t') for l in open(VOCAB) if not l.startswith('#')]
NV=len(rows)  # E rows: NV food names, then gate prompts
GATE_FOOD=5; GATE_NOT=8
PRIOR={'curated':1.5,'usda':-0.3,'aiy':-0.5}
im=Image.open(IMG).convert('RGB'); W,H=im.size
t0=time.time()
# --- SAM encoder: longest side 1024, ImageNet normalisation, pad right/bottom
s=1024/max(W,H); rw,rh=round(W*s),round(H*s)
x=np.zeros((1024,1024,3),np.float32)
x[:rh,:rw]=(np.asarray(im.resize((rw,rh),Image.BILINEAR),np.float32)/255-[0.485,0.456,0.406])/[0.229,0.224,0.225]
ein=enc.get_input_details()[0]; enc.set_tensor(ein['index'], x.transpose(2,0,1)[None].copy()); enc.invoke()
emb=enc.get_tensor(enc.get_output_details()[0]['index'])
t1=time.time()
# --- decoder: one positive click per grid point; skip points already inside a kept mask
din=dec.get_input_details(); dout=dec.get_output_details()
ei=[d for d in din if list(d['shape'])==[1,256,64,64]][0]; pi=[d for d in din if list(d['shape'])==[1,1,1,2]][0]
mo=[d for d in dout if len(d['shape'])==3][0]; so=[d for d in dout if len(d['shape'])==1][0]
dec.set_tensor(ei['index'], emb)
G=8; vh,vw=round(rh/4),round(rw/4)   # valid part of the 256x256 low-res mask
cands=[]
covered=np.zeros((256,256),bool)
for r in range(G):
    for c in range(G):
        px,py=(c+0.5)*rw/G,(r+0.5)*rh/G
        pass
        dec.set_tensor(pi['index'], np.array([[[[px,py]]]],np.float32)); dec.invoke()
        m=dec.get_tensor(mo['index'])[0]>0; sc=float(dec.get_tensor(so['index'])[0])
        m[vh:,:]=False; m[:,vw:]=False
        a=m.sum()/(vh*vw)
        if sc<0.85 or not (0.01<a<0.6): continue
        cands.append((sc,m)); covered|=m
t2=time.time()
cands.sort(key=lambda t:-t[0]); keep=[]
for sc,m in cands:
    if all((m&k).sum()/((m|k).sum()+1)<0.6 for _,k in keep): keep.append((sc,m))
# --- per segment: geometry filter, CLIP gate (grey background) and label (dimmed background)
MEAN=np.array([0.48145466,0.4578275,0.40821073]); STD=np.array([0.26862954,0.26130258,0.27577711])
cin=clip.get_input_details()[0]; cout=clip.get_output_details()[0]
def embed(img):
    a=(np.asarray(img.resize((224,224),Image.BICUBIC),np.float32)/255-MEAN)/STD
    clip.set_tensor(cin['index'], a.transpose(2,0,1)[None].astype(np.float32)); clip.invoke(); return clip.get_tensor(cout['index'])[0]
items=[]
for sc,m in keep:
    ys,xs=np.nonzero(m[:vh,:vw]); x0,x1,y0,y1=xs.min(),xs.max()+1,ys.min(),ys.max()+1
    fill=m.sum()/((x1-x0)*(y1-y0)); area=m.sum()/(vh*vw)
    dbg=f'seg area={area:.3f} fill={fill:.2f} bbox={[int(v) for v in (x0*W/vw,y0*H/vh,x1*W/vw,y1*H/vh)]}'
    if fill<0.35: print(dbg,'-> rim/ring'); continue
    if area<0.015 or max(x1-x0,y1-y0)*W/vw<48: print(dbg,'-> too small'); continue
    # full-res mask & square box
    full=Image.fromarray((m[:vh,:vw]*255).astype(np.uint8)).resize((W,H),Image.BILINEAR)
    fx0,fx1,fy0,fy1=x0*W/vw,x1*W/vw,y0*H/vh,y1*H/vh
    cx,cy=(fx0+fx1)/2,(fy0+fy1)/2; side=max(fx1-fx0,fy1-fy0)*1.15
    box=(int(cx-side/2),int(cy-side/2),int(cx+side/2),int(cy+side/2))
    grey=Image.composite(im,Image.new('RGB',im.size,(118,118,118)),full).crop(box)
    g=embed(grey)@E[NV:].T*100; q=np.exp(g-g.max()); q/=q.sum(); food=q[:GATE_FOOD].sum()
    if food<0.5: print(dbg,f'food={food:.2f} -> not food'); continue
    soft=full.filter(ImageFilter.GaussianBlur(3))
    dim=Image.composite(im,im.point(lambda v:int(v*0.35)),soft).crop(box)
    l=embed(dim)@E[:NV].T*100+np.array([PRIOR[r[8]] for r in rows])
    p=np.exp(l-l.max()); p/=p.sum(); b=int(p.argmax())
    print(dbg,f'food={food:.2f}', rows[b][0], round(float(p[b]),2))
    if p[b]<0.12: print('   unsure, skipped'); continue
    items.append(dict(name=rows[b][0], conf=float(p[b]), area=float(area), row=rows[b]))
t3=time.time()
# --- merge same food; pieces for piece foods; portion from area for the rest
merged={}
for it in items:
    k=it['row'][1]  # USDA food
    if k in merged: merged[k]['n']+=1; merged[k]['area']+=it['area']; merged[k]['conf']=max(merged[k]['conf'],it['conf'])
    else: merged[k]=dict(it, n=1)
tot=0
for v in merged.values():
    r=v['row']; g=float(r[2]); piece=r[9]=='1'
    grams=g*v['n'] if piece else g*min(1.5,max(0.5,(v['area']/0.18)**0.5))
    kcal=float(r[3])*grams/100; tot+=kcal
    print(f"{v['name']:28s} x{v['n']} {grams:5.0f} g {kcal:5.0f} kcal  ({r[1]}, {v['conf']:.2f})")
print(f'total {tot:.0f} kcal | encoder {t1-t0:.1f}s decoder {t2-t1:.1f}s ({len(cands)} masks) clip {t3-t2:.1f}s')
