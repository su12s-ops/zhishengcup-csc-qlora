# -*- coding: utf-8 -*-
"""在给定目录（默认当前目录）从已保存的原始材料重建全部 C 版文件；不删除任何内容。"""
import sys,os,shutil
from pathlib import Path
HERE=Path(__file__).resolve().parent
PACK=list(HERE.parent.glob('packages'))
def prep(dest):
    dest=Path(dest).resolve();dest.mkdir(parents=True,exist_ok=True)
    for n in ['config.json','extra.txt','extra2.txt','prior_lexicon.txt','wiki_allowed.jsonl','downloads.jsonl','news_replacements.txt']:
        if not (dest/n).exists():shutil.copyfile(HERE/n,dest/n)
    for d in ['supplement','raw','original']:
        if (HERE/d).exists() and not (dest/d).exists():shutil.copytree(HERE/d,dest/d)
    if (HERE/'originals_src').exists() and not (dest/'originals_src').exists():shutil.copytree(HERE/'originals_src',dest/'originals_src')
    return dest
def build(dest):
    dest=prep(dest);sys.path[:0]=[str(HERE)]+[str(p) for p in PACK];os.chdir(dest)
    import approve
    from extract import write
    write('rules.jsonl',list(approve.approved()))
    import extract
    docs=[];pool=[]
    for d,ps in extract.documents():
        a=list(extract.candidates(d,ps))
        if a:docs.append(d);pool.extend(a)
    write('documents.jsonl',docs);write('pool.jsonl',pool)
    import prepare;prepare.main()
    import generate;generate.main('pilot',10);generate.main('.',1)
    import release;release.base=dest;release.build()
    print('BUILD_OK',dest,flush=True)
if __name__=='__main__':build(sys.argv[1] if len(sys.argv)>1 else HERE)
