import json,collections
from pypinyin import lazy_pinyin,Style
words=json.load(open('_jieba_words.json',encoding='utf8'))
def pl(w):return [s.rstrip('12345') for s in lazy_pinyin(w,style=Style.TONE3,neutral_tone_with_five=True)]
g=collections.defaultdict(list)
for w,f,pos in words:
    p=pl(w)
    if len(p)==2 and len(p[0])>0 and len(p[1])>0: g[(p[0][0],p[1][0])].append((w,f,p))
out=[]
for key,ws in g.items():
    ws.sort(key=lambda x:-x[1])
    top=[x for x in ws if x[1]>=300][:60]
    for a,fa,pa in top:
        for b,fb,pb in ws:
            if fb<80 or a==b or a[0]==b[0] or a[1]==b[1]: continue
            if pa[0]==pb[0] or pa[1]==pb[1]: continue
            out.append((fa,fb,a,b))
out.sort(reverse=True)
seen=set();lines=[]
for fa,fb,a,b in out:
    if a in seen: continue
    seen.add(a);lines.append(f'{a}>{b}({fb})')
with open('_initial_cands.txt','w',encoding='utf8') as f:
    for n in range(0,min(len(lines),800),8): f.write(' '.join(lines[n:n+8])+'\n')
print(len(out),len(lines))
