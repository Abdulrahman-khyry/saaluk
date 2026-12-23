# Archived draft pre-final-decision SFT builder.
# NOTE: This script still builds the earlier draft with ~25% "meaning" pairs.
# The final Phase-3 decision (see TRAINING_RECIPE.md and phase3_stats.json) was:
# elite-only segments, meaning pairs removed, Jahili poets upsampled 2x in train.
# Keep this file as a provenance reference for the draft; do not treat its
# output as the final Phase-3 SFT mix.
import gzip, json, re, random, collections, os
import numpy as np
from tokenizers import Tokenizer

OUT = os.path.dirname(os.path.abspath(__file__))
TOK = Tokenizer.from_file(os.environ.get('ARABIC_TOKENIZER_JSON', 'tokenizer/tokenizer.json'))
EOS = 2
MAXLEN = 512

ELITE = {
 'المتنبي':'المتنبي','أبو تمام':'أبو تمام','البحتري':'البحتري',
 'أبو العلاء المعري':'أبو العلاء المعري','حسان بن ثابت':'حسان بن ثابت',
 'امرؤ القيس':'امرؤ القيس','زهير بن أبي سلمى':'زهير بن أبي سلمى',
 'عنترة بن شداد':'عنترة بن شداد','ابن الرومي':'ابن الرومي',
 'الشريف الرضي':'الشريف الرضي','بهاء الدين زهير':'بهاء الدين زهير',
 'أحمد شوقي':'أحمد شوقي','حافظ ابراهيم':'حافظ إبراهيم',
 'الفرزدق':'الفرزدق','جرير':'جرير','أبو فراس الحمداني':'أبو فراس الحمداني',
 'ابن زيدون':'ابن زيدون','لسان الدين بن الخطيب':'لسان الدين بن الخطيب',
}
REQUESTED = list(ELITE.values()) + ['الأخطل']

def parse_bayts(text):
    bayts = []
    for line in text.split('\n')[1:]:
        m = re.match(r'<\|sadr\|>\s*(.*?)\s*<\|ajuz\|>\s*(.*)$', line.strip())
        if m:
            bayts.append((m.group(1).strip(), m.group(2).strip()))
    return bayts

def chunks(bayts):
    n = len(bayts)
    if n < 2:
        return []
    k = max(1, round(n / 4))
    sizes = [n // k + (1 if i < n % k else 0) for i in range(k)]
    # fix any size 1 or >6 by merging/splitting simply
    out, i = [], 0
    for s in sizes:
        if s == 1 and out:
            out[-1].extend(bayts[i:i+1])
        else:
            out.append(bayts[i:i+s])
        i += s
    return [c for c in out if 2 <= len(c) <= 7]

elite_examples = []
poet_poems = collections.Counter(); poet_bayts = collections.Counter()
seen = set(); dropped_single = 0
with gzip.open(os.environ.get('ARABIC_VERIFIED_POEMS_GOLD', 'data/verified_poems_gold.jsonl.gz'),'rt',encoding='utf-8') as f:
    for line in f:
        r = json.loads(line)
        if r['poet'] not in ELITE:
            continue
        bayts = parse_bayts(r['text'])
        if not bayts:
            continue
        poet_poems[ELITE[r['poet']]] += 1
        poet_bayts[ELITE[r['poet']]] += len(bayts)
        cs = chunks(bayts)
        if not cs:
            dropped_single += 1
        for c in cs:
            body = '\n'.join(f"{s}  {a}" for s, a in c)
            text = f"<|bahr:{r['meter']}|> <|rawi:{r['rawi']}|>\n{body}"
            if text in seen:
                continue
            seen.add(text)
            elite_examples.append({'kind':'elite','poet':ELITE[r['poet']],
                'meter':r['meter'],'rawi':r['rawi'],'bayts':len(c),'text':text,
                'mask_upto_chars':0})

# --- meaning pairs from shuruh ---
IRAB = ['الواو عاطفة','إعراب','مبتدأ','خبر','فاعل','مفعول به','جار ومجرور','في محل']
DIAC = re.compile(r'[\u064b-\u0652\u0670]')
def clean_prose(t):
    t = t.replace('&nbsp;',' ')
    t = re.sub(r'\s+',' ',t).strip()
    return t

pairs = []
with gzip.open(os.environ.get('ARABIC_ASHAAR_SHURUH', 'data/ashaar_shuruh_prose.jsonl.gz'),'rt',encoding='utf-8') as f:
    for line in f:
        r = json.loads(line)
        prose = clean_prose(r['text'])
        words = prose.split()
        if not (20 <= len(words) <= 220):
            continue
        if sum(prose.count(m) for m in IRAB) >= 2:
            continue
        sb = r.get('sample_bayt','')
        if '#' not in sb:
            continue
        sadr, ajuz = [x.strip() for x in sb.split('#',1)]
        if len(sadr.split()) < 3 or len(ajuz.split()) < 3:
            continue
        rawi = DIAC.sub('', ajuz)[-1]
        meaning = ' '.join(words[:90])
        prompt = f"<|bahr:{r['meter']}|> <|rawi:{rawi}|> <|ma'na|> {meaning}\n"
        text = prompt + f"{sadr}  {ajuz}"
        if text in seen:
            continue
        seen.add(text)
        pairs.append({'kind':'pair','poet':r['poet'],'meter':r['meter'],
            'rawi':rawi,'bayts':1,'text':text,'mask_upto_chars':len(prompt)})

random.Random(7).shuffle(pairs)

def encode(ex):
    ids = TOK.encode(ex['text']).ids[:MAXLEN-1] + [EOS]
    if ex['mask_upto_chars'] > 0:
        # token boundary: encode prompt separately; tokenizer is BPE, prompt ends with \n
        prompt_ids = TOK.encode(ex['text'][:ex['mask_upto_chars']]).ids
        n_mask = min(len(prompt_ids), len(ids))
        labels = [-100]*n_mask + ids[n_mask:]
    else:
        labels = list(ids)
    return ids, labels

for ex in elite_examples + pairs:
    ids, labels = encode(ex)
    ex['input_ids'] = ids; ex['labels'] = labels; ex['tokens'] = len(ids)

elite_tokens = sum(e['tokens'] for e in elite_examples)
# select pairs to hit ~25% of total tokens
target_pair_tokens = elite_tokens * 0.25 / 0.75
sel, acc = [], 0
for p in pairs:
    if acc >= target_pair_tokens:
        break
    sel.append(p); acc += p['tokens']
pairs = sel
pair_tokens = acc

all_ex = elite_examples + pairs
random.Random(11).shuffle(all_ex)
n_val = max(1, int(len(all_ex)*0.02))
val, train = all_ex[:n_val], all_ex[n_val:]

def save(name, data):
    with open(os.path.join(OUT,name),'w') as f:
        for e in data:
            f.write(json.dumps({k:e[k] for k in
                ('kind','poet','meter','rawi','bayts','text','input_ids','labels','tokens')},
                ensure_ascii=False)+'\n')

save('sft_train.jsonl', train)
save('sft_val.jsonl', val)

stats = {
 'poet_poems': dict(poet_poems), 'poet_bayts': dict(poet_bayts),
 'missing_poets': [p for p in REQUESTED if poet_poems.get(p,0)==0],
 'dropped_single_bayt_poems': dropped_single,
 'elite_segments': len(elite_examples), 'elite_tokens': elite_tokens,
 'pairs': len(pairs), 'pair_tokens': pair_tokens,
 'total_tokens': elite_tokens+pair_tokens,
 'pair_token_share': pair_tokens/(elite_tokens+pair_tokens),
 'train_examples': len(train), 'val_examples': len(val),
 'train_tokens': sum(e['tokens'] for e in train),
 'val_tokens': sum(e['tokens'] for e in val),
 'max_len': max(e['tokens'] for e in all_ex),
 'avg_len': sum(e['tokens'] for e in all_ex)/len(all_ex),
}
json.dump(stats, open(os.path.join(OUT,'stats.json'),'w'), ensure_ascii=False, indent=1)
print(json.dumps(stats, ensure_ascii=False, indent=1))
