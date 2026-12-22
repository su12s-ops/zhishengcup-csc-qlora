from pathlib import Path
import re,collections
root=Path('original');src=Path('originals_src')
have=collections.Counter()
for p in root.glob('*.txt'):
    m=re.fullmatch(r'(.+?)(\d+)',p.stem)
    have[m[1]]=max(have[m[1]],int(m[2]))
existing={l for p in root.glob('*.txt') for l in p.read_text('utf8').splitlines() if l}
seen=set(existing);added=0;bad=[]
for f in sorted(src.glob('*.txt')):
    scene=f.stem
    docs=[d.strip().splitlines() for d in re.split(r'\n\s*\n',f.read_text('utf8').strip()) if d.strip()]
    for doc in docs:
        for s in doc:
            s=s.strip()
            if not 10<=len(s)<=80 or not re.fullmatch('[一-龥，、；]+[。？！]',s):bad.append((scene,len(s),s))
            if s in seen:bad.append((scene,'dup',s))
            seen.add(s)
        if any(b[0]==scene and b[1]=='dup' for b in bad[-len(doc):]):continue
        have[scene]+=1;added+=len(doc)
        (root/(scene+str(have[scene])+'.txt')).write_text('\n'.join(doc)+'\n','utf8')
print('added sentences',added,'files',sum(1 for p in root.glob('*.txt')))
print('bad',bad[:20])
for p in sorted(root.glob('*.txt')):
    ls=p.read_text('utf8').splitlines()
    print(p.name,len(ls),min(map(len,ls)),max(map(len,ls)))
