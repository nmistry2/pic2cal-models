"""Text embeddings for the phone: one fp16 row per vocab name, then the food-gate prompts."""
import torch, open_clip, numpy as np, sys
name, pre, out = sys.argv[1], sys.argv[2], sys.argv[3]
model, _, _ = open_clip.create_model_and_transforms(name, pretrained=pre); model.eval(); tok=open_clip.get_tokenizer(name)
names=[l.split('\t')[0] for l in open('food_vocab.tsv') if not l.startswith('#')]
T=['a photo of {}, a type of food.','a close-up photo of {}.','{} on a plate.']
GATE=['a photo of food.','a photo of a dish of food.','a photo of bread.','a photo of a salad.','a photo of a drink.',
      'a photo of an empty plate.','a photo of the shiny rim of a metal plate.','a photo of an empty part of a brass plate.','a photo of a table top.','a photo of an empty bowl.','a photo of a drinking glass.','a photo of a reflection on metal.','a photo of a blurry background.']
rows=[]
with torch.no_grad():
    for i in range(0,len(names),128):
        b=names[i:i+128]; e=0
        for t in T:
            x=model.encode_text(tok([t.format(n) for n in b])).float(); e=e+x/x.norm(dim=-1,keepdim=True)
        rows.append(e/e.norm(dim=-1,keepdim=True))
    g=model.encode_text(tok(GATE)).float(); rows.append(g/g.norm(dim=-1,keepdim=True))
E=torch.cat(rows).numpy().astype(np.float16); E.tofile(out); print(E.shape)
