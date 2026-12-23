import os
import gzip,json,re,unicodedata,time
from collections import Counter,defaultdict
from pathlib import Path
BASE=Path(os.environ.get('ARABIC_DATASETS_DIR', 'work_dir/arabic-model-pro/datasets_v2'))
OUT=Path(os.environ.get('ARABIC_SOURCE_AUDIT_OUT', 'work_dir/audit_one_billion_sources.json'))
DIAC=re.compile(r'[\u064b-\u065f\u0670\u06e5\u06e6]')
def strip(s):
    s=DIAC.sub('',s or '')
    return s.replace('أ','ا').replace('إ','ا').replace('آ','ا').replace('ٱ','ا').replace('ى','ي').replace('ة','ه')
HAD=re.compile(r'حدثنا|اخبرنا|انبانا|حدثني|رواه|اسناده|عن النبي|صلى الله عليه وسلم')
FIQH=re.compile(r'الفقهاء|الشافعيه|الحنفيه|المالكيه|الحنابله|المساله|لا يجوز|يجوز|فرض|واجب|حرام|حلال|المذهب')
LIT=re.compile(r'الشعر|الشاعر|القصيده|الديوان|الادب|البلاغه|البيان|البديع|الفصاحه|المقامه|الخطبه|الرسائل|النثر|الحكايه|القصة|الامثال|الاديب|الادباء')
LEX=re.compile(r'النحو|النحاه|الصرف|التصريف|الاعراب|المعجم|القاموس|لسان العرب|تاج العروس|مقاييس اللغه|النقد الادبي|دلائل الاعجاز|اسرار البلاغه|سيبويه')
result={}
# Shamela categories/books
cat_words=Counter(); cat_docs=Counter(); books=defaultdict(set); total_words=0; total_docs=0; t0=time.time()
for p in sorted((BASE/'shamela_clean').glob('shard_*.jsonl.gz')):
    with gzip.open(p,'rt',encoding='utf-8') as f:
        for line in f:
            d=json.loads(line); meta=d.get('meta') or {}; cat=meta.get('category') or 'غير مصنف'; w=int(d.get('words') or len((d.get('text') or '').split()))
            cat_words[cat]+=w; cat_docs[cat]+=1; books[cat].add(str(meta.get('book_id') or meta.get('book_title') or ''))
            total_words+=w; total_docs+=1
    print('shamela',p.name,total_docs,total_words,round(time.time()-t0,1),flush=True)
result['shamela']={'docs':total_docs,'words':total_words,'categories':{c:{'words':cat_words[c],'docs':cat_docs[c],'books':len(books[c])} for c in cat_words}}
# Tashkeel tiers
tiers=Counter(); tier_docs=Counter(); origins=Counter(); origin_docs=Counter(); total_words=0; total_docs=0; t0=time.time()
for p in sorted((BASE/'tashkeel_ar').glob('shard_*.jsonl.gz')):
    with gzip.open(p,'rt',encoding='utf-8') as f:
        for line in f:
            d=json.loads(line); text=d.get('text') or ''; w=int(d.get('words') or len(text.split())); meta=d.get('meta') or {}; origin=meta.get('orig_source') or 'unknown'
            plain=strip(text); had=len(HAD.findall(plain)); fiqh=len(FIQH.findall(plain)); lit=len(LIT.findall(plain)); lex=len(LEX.findall(plain)); hashes=text.count('#')
            if origin in ('quran','hadith'):
                tier='exclude_quran_hadith_source'
            elif origin=='ashaar' or hashes>=3:
                tier='exclude_poetry_like'
            elif lit>0 and had==0 and fiqh<=1:
                tier='A_literary_clean'
            elif had==0 and fiqh<=1:
                tier='B_general_vocalized_clean'
            elif lit>0 and had<=1 and fiqh<=2:
                tier='C_literary_borderline'
            elif lex>0 and had<=1:
                tier='D_lexicon_borderline'
            else:
                tier='exclude_hadith_fiqh_like'
            tiers[tier]+=w; tier_docs[tier]+=1; origins[origin]+=w; origin_docs[origin]+=1; total_words+=w; total_docs+=1
    print('tashkeel',p.name,total_docs,total_words,round(time.time()-t0,1),flush=True)
result['tashkeel']={'docs':total_docs,'words':total_words,'tiers_words':dict(tiers),'tiers_docs':dict(tier_docs),'origins_words':dict(origins),'origins_docs':dict(origin_docs)}
OUT.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
print('AUDIT_DONE',OUT,flush=True)
