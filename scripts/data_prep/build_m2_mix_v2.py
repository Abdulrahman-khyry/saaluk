import os
import gzip,json,re,random,sys,time,unicodedata
from collections import Counter
from pathlib import Path
ROOT=Path(os.environ.get('ARABIC_MODEL_PLANNING_ROOT','arabic-model-planning'))
sys.path.insert(0,str(ROOT/'poetry-m0/tokenizer')); sys.path.insert(0,str(ROOT/'poetry-m0/arudbench_ood'))
# Release-package bootstrap: prefer bundled normalizer/leakage_guard copies.
_REPO_ROOT=Path(__file__).resolve().parents[2]
for _bundled in (_REPO_ROOT/'scripts'/'tokenizer',_REPO_ROOT/'eval'/'arudbench_ood',_REPO_ROOT/'app'/'core'):
    if str(_bundled) not in sys.path: sys.path.insert(0,str(_bundled))
from normalizer import normalize_poetry_canonical
from leakage_guard import LeakageGuard
from tokenizers import Tokenizer
_tok_path=ROOT/'poetry-m0/tokenizer/tokenizer-shair-hybrid-36k.json'
if not _tok_path.is_file(): _tok_path=_REPO_ROOT/'tokenizer'/'tokenizer.json'
tok=Tokenizer.from_file(str(_tok_path))
guard=LeakageGuard()
rng=random.Random(42)
def strip(s): return ''.join(c for c in s if unicodedata.category(c)!='Mn')
def ntok(t): return len(tok.encode(t).ids)
out=[]; stats=Counter()
# POETRY segments + extra singles
CAP={'mutadarak':1.5,'madid':2,'hazaj':2,'muqtadab':4,'mudari':5.5,'munsarih':1.25,'mujtath':1.25}
segs=[json.loads(l) for l in gzip.open('poetry/contiguous_segments.jsonl.gz','rt',encoding='utf-8')]
seen=set()
for p in ['poetry/verified_bayts_flat.jsonl.gz','poetry/verified_bayts_unlabeled_flat.jsonl.gz']:
    for l in gzip.open(p,'rt',encoding='utf-8'):
        d=json.loads(l); seen.add(strip(d['sadr'])+'|'+strip(d['ajuz']))
inseg=set()
for s in segs:
    for a,b in s['bayts']: inseg.add(strip(a)+'|'+strip(b))
extra=[]
for p in ['poetry/verified_bayts_flat.jsonl.gz','poetry/verified_bayts_unlabeled_flat.jsonl.gz']:
    for l in gzip.open(p,'rt',encoding='utf-8'):
        d=json.loads(l)
        if strip(d['sadr'])+'|'+strip(d['ajuz']) not in inseg:
            extra.append({'kind':'single','meter':d['meter'],'rawi':d['rawi'],'poet':d['poet'],'bayts':[[d['sadr'],d['ajuz']]]})
segs+=extra; print('segs',len(segs),'extra singles',len(extra),flush=True)
for s in segs:
    lines='\n'.join(f"<|sadr|> {a} <|ajuz|> {b}" for a,b in s['bayts'])
    header=f"<|bahr:{s['meter']}|> <|rawi:{s['rawi']}|>\n" if rng.random()<0.65 else ""
    text=header+lines
    reps=CAP.get(s['meter'],1)
    whole=int(reps); frac=reps-whole
    n=whole+(1 if rng.random()<frac else 0)
    for _ in range(n):
        out.append({'bucket':'poetry','text':text}); stats['poetry']+=ntok(text)
print('poetry tokens',stats['poetry'],flush=True)
# targets based on poetry 52%
total_target=int(stats['poetry']/0.52)
targets={'prose':int(total_target*0.29),'lit':int(total_target*0.08),'modern':int(total_target*0.105)}
print('targets',targets,'total',total_target,flush=True)
HADITH=re.compile(r'حدثنا|أخبرنا|اخبرنا|أنبأنا|انبانا|حدثني|ابن معين|رواه البخاري|رواه مسلم|إسناده صحيح|اسناده صحيح')
LIT=re.compile(r'شعر|شاعر|قصيد|ديوان|أدب|بلاغ|نحو|صرف|معجم|قاموس|عروض|قافي|نقد|لغو|معلق|بيان|بديع|فصاح|مقام|خطاب|كاتب|أديب|لسان العرب|سيبويه|الجاحظ|المبرد|الأصمعي|المتنبي|البحتري|المعري')
# shuruh first into lit (keep bayts, block heldout poets)
for l in gzip.open('poetry/ashaar_shuruh_prose.jsonl.gz','rt',encoding='utf-8'):
    d=json.loads(l)
    if guard.is_poet_blocked(d['poet']) if hasattr(guard,'is_poet_blocked') else False: continue
    t=normalize_poetry_canonical(d['text'],explicit_sukun=True)
    out.append({'bucket':'lit','text':t}); stats['lit']+=ntok(t)
print('shuruh lit tokens',stats['lit'],flush=True)
# tashkeel prose + lit
docs=[]
for i in range(4):
    for l in gzip.open(f'raw/tashkeel_ar/shard_{i:04d}.jsonl.gz','rt',encoding='utf-8'):
        d=json.loads(l); docs.append(d)
rng.shuffle(docs); print('tashkeel docs',len(docs),flush=True)
for d in docs:
    if stats['prose']>=targets['prose'] and stats['lit']>=targets['lit']: break
    txt=d['text']; plain=strip(txt)
    if len(HADITH.findall(plain))>=2: continue
    lines=[ln.strip() for ln in txt.split('\n') if ln.strip() and '#' not in ln]
    if not lines: continue
    t=normalize_poetry_canonical('\n'.join(lines),explicit_sukun=True)
    if len(t)<200: continue
    is_lit=bool(LIT.search(plain[:2000]))
    bucket='lit' if (is_lit and stats['lit']<targets['lit']) else 'prose'
    if stats[bucket]>=targets[bucket]: continue
    out.append({'bucket':bucket,'text':t}); stats[bucket]+=ntok(t)
print('after tashkeel',dict(stats),flush=True)
# modern wikipedia cleaned
TAIL=re.compile(r'\n(?:أعلام|توأمة|مراجع|انظر أيضاً|انظر ايضا|روابط خارجية|المصادر).*',re.S)
for l in gzip.open('raw/modern_prose/wikipedia_ar_shard_0000.jsonl.gz','rt',encoding='utf-8'):
    if stats['modern']>=targets['modern']: break
    d=json.loads(l); t=d['text']
    if d.get('words',0)<100: continue
    t=t.replace('[عدل]',''); t=TAIL.sub('',t).strip()
    if len(t)<400: continue
    out.append({'bucket':'modern','text':t}); stats['modern']+=ntok(t)
print('final',dict(stats),'total',sum(stats.values()),flush=True)
rng.shuffle(out)
val=out[:2000]; train=out[2000:]
import os; os.makedirs('mix',exist_ok=True)
for name,data in [('mix/m2_mix_train.jsonl.gz',train),('mix/m2_mix_val.jsonl.gz',val)]:
    with gzip.open(name,'wt',encoding='utf-8') as f:
        for o in data: f.write(json.dumps(o,ensure_ascii=False)+'\n')
    print(name,len(data))
json.dump({'tokens':dict(stats),'total':sum(stats.values()),'docs':len(out)},open('mix/mix_manifest_v2.json','w'),ensure_ascii=False,indent=1)
