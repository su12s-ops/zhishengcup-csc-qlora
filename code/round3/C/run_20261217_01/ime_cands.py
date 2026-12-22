import json,collections
from pypinyin import lazy_pinyin,Style
words=json.load(open('_jieba_words.json',encoding='utf8'))
g=collections.defaultdict(list)
for w,f,pos in words:
    key=tuple(s.rstrip('12345') for s in lazy_pinyin(w,style=Style.TONE3,neutral_tone_with_five=True))
    if len(key)==2: g[key].append((w,f,pos))
out=[]
for key,ws in g.items():
    if len(ws)<2: continue
    ws.sort(key=lambda x:-x[1])
    for a,fa,_ in ws:
        for b,fb,_ in ws:
            if a==b or fa<400 or fb<120: continue
            if a[0]==b[0] or a[1]==b[1]: continue
            out.append((fa,fb,a,b))
out.sort(reverse=True)
with open('_ime_cands.txt','w',encoding='utf8') as f:
    for n,(fa,fb,a,b) in enumerate(out[:1200]):
        f.write(f'{a}>{b}({fb}) ')
        if n%8==7: f.write('\n')
print(len(out))
