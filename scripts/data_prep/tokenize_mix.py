import gzip,json,array
from tokenizers import Tokenizer
tok=Tokenizer.from_file('../poetry-m0/tokenizer/tokenizer-shair-hybrid-36k.json')
for name in ['train','val']:
    arr=array.array('H'); n=0
    for l in gzip.open(f'mix/m2_mix_{name}.jsonl.gz','rt',encoding='utf-8'):
        d=json.loads(l); ids=tok.encode(d['text']).ids; arr.extend(ids); arr.append(2); n+=1
    open(f'mix/m2_mix_{name}_h36k.bin','wb').write(arr.tobytes())
    print(name,n,len(arr))
