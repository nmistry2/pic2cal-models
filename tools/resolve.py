import math, re, collections, sys
ROWS=[l.rstrip('\n').split('\t') for l in open('/home/claude/aistudio-wt/core/analysis/src/main/assets/usda_fndds_foods.tsv') if not l.startswith('#')]
STOP=set('and or with without in of a the nfs ns from made style type to as on for plain no added fat regular'.split())
SOFT={'raw','cooked','fresh','boiled','steamed','brewed'}
def toks(s):
    out=[]
    for w in re.findall(r"[a-zà-ÿ]+", s.lower()):
        if w in STOP or len(w)<2: continue
        if w.endswith('ies'): w=w[:-3]+'y'
        elif w.endswith('es') and len(w)>4 and not w.endswith('ses'): w=w[:-2]
        elif w.endswith('s') and len(w)>3: w=w[:-1]
        out.append(w)
    return out
RT=[toks(r[0]) for r in ROWS]; DF=collections.Counter()
for t in RT: DF.update(set(t))
N=len(ROWS); idf=lambda w: math.log((N+1)/(DF.get(w,0)+1))+1
def match(q):
    lt=toks(q)
    if not lt: return None
    tot=sum(idf(w) for w in lt); head=lt[-1]; best=None
    for i,t in enumerate(RT):
        s=set(t); inter=[w for w in lt if w in s]
        if not inter: continue
        sc=sum(idf(w) for w in inter)/tot+0.25*(head in s)+0.1*(bool(t) and t[0]==head)-0.04*len(s-set(lt)-SOFT)
        # all query words present: strong bonus
        if len(set(inter))==len(set(lt)): sc+=0.1
        if best is None or sc>best[0]: best=(sc,i)
    return best and (best[0], ROWS[best[1]])
if __name__=='__main__':
    for line in open('curated.txt'):
        if line.startswith('#') or not line.strip(): continue
        name,_,q=[x.strip() for x in line.partition('|')]
        m=match(q or name)
        flag='' if m and m[0]>=1.1 else '  <<<'
        print(f"{name:28s} -> {m[1][0] if m else None} ({m[0]:.2f}) {m[1][3] if m else ''}kcal/100g{flag}")
