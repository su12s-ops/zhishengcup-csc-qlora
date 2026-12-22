"""Synthetic fixtures only, never appended to the original corpus or release."""
import json
from pathlib import Path
import c211_common as C
import c211_protection as P

def main():
    cases=[]
    def name_case(label,c,w,expected=True,minimum_hits=1):
        row={'text_correct':c,'text_wrong':w};spans=P.detect(c,C.HERE);hits=P.changed_hits(row,spans)
        passed=(len(hits)>=minimum_hits) if expected else not hits
        cases.append({'case':label,'correct':c,'wrong':w,'expected_block':expected,'hits':hits,'passed':passed})
    name_case('C2-0426_actual',
      '隐匿于八百津町的杉原千亩纪念馆，则铭记着杉原千亩拯救数百名犹太难民免遭大屠杀的义举。',
      '隐匿于八百津町的杉原干没记念馆，则铭记着杉原千亩拯救数百名犹太难民免遭大屠杀的义举。',minimum_hits=2)
    name_case('person_second_occurrence','杉原千亩来到这里，杉原千亩参观了展览。','杉原千亩来到这里，杉原干亩参观了展览。')
    name_case('person_ordinary_context','刘丰认真阅读了这份公开的材料。','刘封认真阅读了这份公开的材料。')
    name_case('unseen_person_in_reporter_context','记者陈云峰表示活动已经开始。','记者陈云峰表未活动已经开始。',expected=False)
    name_case('unseen_person_edited','记者陈云峰表示活动已经开始。','记者陈云锋表示活动已经开始。')
    name_case('unseen_memorial','新建的陈云峰纪念馆今天正式开放。','新建的陈云锋纪念馆今天正式开放。')
    name_case('place','车辆今天从朝阳区出发前往目的地。','车辆今天从朝杨区出发前往目的地。')
    name_case('unseen_place','游客前往临江市参观当地的展览。','游客前往临江巿参观当地的展览。')
    name_case('organization_full_suffix','世界动物卫生组织今天发布了报告。','世界动物卫声组织今天发布了报告。')
    name_case('organization_alias','世卫组织今天发布了新的报告。','世卫组识今天发布了新的报告。')
    name_case('organization_unseen','国家数字档案管理局今天发布报告。','国家数字档案管埋局今天发布报告。')
    name_case('institution_inside_name','罗杰斯、布朗和罗杰斯律师事务所今天发布报告。','罗杰斯、布朗和罗杰斯律诗事务所今天发布报告。')
    name_case('ship_name','德皇威廉二世号随后离开港口。','德皇威连二世号随后离开港口。')
    name_case('nested_name_clean_preserved','杉原千亩纪念馆今天向游客开放。','杉原千亩纪念馆今天向游客开放。',expected=False)
    c='杉原千亩纪念馆今天向游客开放。';w='杉原干亩纪念馆今天向游客开放。'
    cases.append({'case':'name_numeral_homograph_not_numeric',
                  'passed':not P.changed_hits({'text_correct':c,'text_wrong':w},P.numeric_spans(c,P.detect(c,C.HERE)))})
    name_case('valid_name_allowed_in_wrong_sentence','杉原千亩纪念馆的展览吸引了许多游客。','杉原千亩纪念馆的展览吸饮了许多游客。',expected=False)
    name_case('common_industry','朝阳产业的发展需要长期投入。','朝杨产业的发展需要长期投入。',expected=False)
    name_case('common_weather','大风大浪过后这里终于天晴了。','大风大烂过后这里终于天晴了。',expected=False)
    name_case('common_technical','测试运行需要先初始化类型系统。','测试运形需要先初始化类型系统。',expected=False)
    name_case('common_noun_observatory','山顶新建了一个天文台供学生学习。','山顶新建了一个天文台供学生学系。',expected=False)
    name_case('common_noun_not_entity','山顶新建了一个天文台供学生学习。','山顶新建了一个天纹台供学生学习。',expected=False)
    for name in ['国家政务大数据平台','国家企业信用信息公示系统','全国信用信息共享平台','全国职称评审信息查询系统']:
        name_case('required_'+name,'这是'+name+'的说明。','这是'+name[:2]+'证'+name[3:]+'的说明。')
    for c,w,expect in [('河水淹没了四分之一的田地。','河水淹没了嗣峰之一的田地。',True),
                       ('他每天节省每一分钱用于治病。','他每天节省每一丰钱用于治病。',True),
                       ('展望明天有零散骤雨。','展望明天有琳散骤雨。',False),
                       ('这项工作十分重要。','这项工作失分重要。',False),
                       ('我们一般一起开展这项工作。','我们翼板意气开展这项工作。',False),
                       ('此项操作可以将资源化整为零。','此项操作可以将资源化整为临。',False)]:
        hits=P.changed_hits({'text_correct':c,'text_wrong':w},P.numeric_spans(c))
        cases.append({'case':'numeric_context_'+c,'expected_block':expect,'hits':hits,'passed':bool(hits)==expect})
    for n,expected in [(9,None),(10,'10-20'),(20,'10-20'),(21,'21-30'),(30,'21-30'),(31,'31-40'),(40,'31-40'),(41,'41-50'),(50,'41-50'),(51,'51-60'),(60,'51-60'),(61,'61-70'),(70,'61-70'),(71,'71-80'),(80,'71-80'),(81,None)]:
        cases.append({'case':'length_'+str(n),'passed':C.bucket(n)==expected})
    # Ensure stricter changed-character policy is not used as a sentence-wide filter.
    cases.append({'case':'changed_character_commonness','passed':C.common_char('的') and not C.common_char('嗭') and not C.common_char('鍗')})
    import importlib.util
    spec=importlib.util.spec_from_file_location('dup',C.HERE/'20_duplicate_check.py');dup=importlib.util.module_from_spec(spec);spec.loader.exec_module(dup)
    cases.append({'case':'jaccard_independent_trigger','passed':dup.triggers(0,0,0.5)==['jac3']})
    # Independent insertion/deletion dynamic program checks the bit-parallel rewrite.
    import random
    rng=random.Random(211);pairs=[]
    for _ in range(300):
        pairs.append((''.join(rng.choices('中文核对样本甲乙丙abc',k=rng.randrange(25))),
                      ''.join(rng.choices('中文核对样本甲乙丙abc',k=rng.randrange(25)))))
    original,_,_=C.source_rows();values=list(original.values())
    for _ in range(200):
        a,b=rng.sample(values,2);pairs.append((a['text_correct'],b['text_wrong']))
    def dp_ratio(a,b):
        row=list(range(len(b)+1))
        for i,ca in enumerate(a,1):
            new=[i]
            for j,cb in enumerate(b,1): new.append(row[j-1] if ca==cb else min(row[j],new[j-1])+1)
            row=new
        return 100*(1-row[-1]/(len(a)+len(b))) if a or b else 100.0
    mismatches=[]
    for a,b in pairs:
        alphabet={};pa,pb=dup.prepare(a,alphabet),dup.prepare(b,alphabet);expected=dp_ratio(a,b)
        for cutoff in [0,78,82]:
            actual=dup.indel_ratio(pa,pb,cutoff)
            target=expected if expected+1e-10>=cutoff else 0.0
            if abs(actual-target)>1e-9: mismatches.append([a,b,cutoff,expected,actual])
    cases.append({'case':'indel_equivalence_500_pairs_3_thresholds','comparisons':1500,'mismatches':mismatches,'passed':not mismatches})
    cases.append({'case':'duplicate_positive_detection','passed':dup.triggers(100,100,1)==['orig','mask','jac3']})
    result={'n':len(cases),'passed':sum(x['passed'] for x in cases),'cases':cases,
            'note':'Regression fixtures are tests only; corpus has exactly the original 1000 unchanged sample pairs.',
            'code_sha256':{p.name:C.sha_file(p) for p in C.HERE.glob('*.py')}}
    C.dump(C.HERE/'08_regression_results.json',result);print(json.dumps({'n':result['n'],'passed':result['passed']}))
    return 0 if result['n']==result['passed'] else 1

if __name__=='__main__': raise SystemExit(main())
