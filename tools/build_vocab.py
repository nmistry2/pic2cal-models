"""Builds the zero-shot food vocabulary: names CLIP scores segments against, each
with USDA nutrition per 100 g and a typical serving. Output: food_vocab.tsv"""
import re, sys
sys.path.insert(0, '/home/claude/clipfood'); import resolve
A='/home/claude/aistudio-wt/core/analysis/src/main/assets/'
by={r[0]: r for r in resolve.ROWS}
CATSKIP=re.compile(r'not included|liquor|dressings and vegetable oils|formula|cereal bars|candy|ready-to-eat cereal|cream substitutes|powders|nutritional|nutrition bars|diet|baby|sugar substitutes|butter and animal fats|sugars and honey|water|flavored milk|milk, (reduced|nonfat|lowfat)', re.I)
vocab={}  # key: normalized name -> row
def add(name, usda, src, grams=None, piece=0):
    key=re.sub(r'[^a-z ]','',name.lower()).strip()
    if not key or key in vocab: return
    g=float(grams or usda[2] or 100)
    vocab[key]=[name, usda[0], int(round(g)), usda[3], usda[4], usda[5], usda[6], usda[7], src, piece]
# 1. curated plate items (sides, breads, drinks…)
for line in open('curated.txt'):
    if line.startswith('#') or not line.strip(): continue
    name,q,g,pc=[x.strip() for x in line.split('|')]
    r = by[q[1:]] if q.startswith('=') else resolve.match(q or name)[1]
    add(name, r, 'curated', grams=int(g) or None, piece=int(pc))
# 2. dishes of the AIY classifier that have USDA nutrition (matched or by kind of dish)
for line in open(A+'food_nutrition.tsv'):
    if line.startswith('#'): continue
    f=line.rstrip('\n').split('\t')
    if len(f)<9 or f[2] not in 'uc' or not f[1] or f[0].startswith('/'): continue
    r=by.get(f[1])
    if r and not CATSKIP.search(r[1]): add(f[0], r, 'aiy')
# 3. short USDA dish names (no qualifiers), skipping baby food, formula, supplements
SKIP=re.compile(r'baby|toddler|formula|infant|supplement|nutrition bar|meal replacement|armadillo|opossum|squirrel|raccoon|frog|turtle|liquid sweetener|drippings|oil$', re.I)
for r in resolve.ROWS:
    n=r[0]
    if ',' in n or '(' in n or len(n.split())>4 or SKIP.search(n) or SKIP.search(r[1]) or CATSKIP.search(r[1]): continue
    add(n[0].lower()+n[1:] if not n[:2].isupper() else n, r, 'usda')
rows=sorted(vocab.values(), key=lambda v: (v[8]!='curated', v[0].lower()))
with open('food_vocab.tsv','w') as f:
    f.write('# Pic2Cal zero-shot food names (row i = text embedding i). Nutrition per 100 g from USDA FoodData Central survey foods (FNDDS 2021-2023, public domain).\n')
    f.write('# columns: name, usda_food, grams (serving, or one piece), kcal, carbs_g, sugar_g, fat_g, protein_g (per 100 g), source, piece (1 = count pieces)\n')
    for v in rows: f.write('\t'.join(str(x) for x in v)+'\n')
import collections; print(len(rows), collections.Counter(v[8] for v in rows))
