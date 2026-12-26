# صعلوك v2.5 — الكود والأدوات

[English](README.md) | العربية | [تجربة مباشرة](https://saaluk.streamlit.app/) | [الأوزان على Hugging Face](https://huggingface.co/alucardx2010/saaluk)

> النسخة الإنجليزية في [`README.md`](README.md) هي الواجهة الدولية للمشروع، وهذه هي النسخة العربية الكاملة.

> **جرّبه مباشرة: [saaluk.streamlit.app](https://saaluk.streamlit.app/)** — شعر وشات وإكمال base والمدقق العروضي المستقل في واجهة واحدة. يعمل على CPU مجاني بنسخة نموذج واحدة في الذاكرة في كل مرة، فأول طلب في أي تبويب يحمّل أوزانه وقد يأخذ التوليد 20–60 ثانية؛ أما المدقق فلا يحتاج أوزانًا ويرد في أجزاء من الثانية. وهناك مرآة مؤقتة على جهاز المؤلف في [demo.saaluk.me](https://demo.saaluk.me/) وقد تكون غير متاحة.

![صعلوك](assets/saaluk-cover.png)

> **In English:** Sa'luk (صعلوك) v2.5 is a 127.4M-parameter Arabic classical poetry language model trained from scratch, with a hybrid prosody-aware tokenizer (36,864 tokens), an independent arud (prosody) verifier covering 16 meters, and a branched generation protocol that searches, verifies and reranks candidates instead of trusting raw sampling. Code is AGPL-3.0-or-later; weights, benchmark and docs are CC-BY-NC-SA-4.0. The rest of this README is in Arabic.
>
> مثال بيت مولّد فعليًا بالبروتوكول المتشعّب (بدون معجم، من `eval/results/branched_results.json` قسم `none`، بحر المتقارب وروي الباء، واجتاز إعادة التحقق بالمُدقِّق العروضي المستقل):
>
> وَأَصْبَحَ فِي الْحَسْنِ مَا بَيْنَنَا &nbsp;&nbsp; وَكَمْ لَوْعَةٍ مِنْ أَصِيبِ الشَّغَبْ
>
> ده ناتج بحث متشعّب + تحقق + إعادة ترتيب، مش توليد خام من محاولة واحدة — والمعنى هو الحد الأقصى الحالي للنموذج، زي ما هو موضح في [القيود](#القيود).

مستودع الكود والأدوات المرافق ل**صعلوك (Sa'luk) v2.5** — نموذج شعر عربي كلاسيكي 127.4M معامل، مُدرَّب من الصفر. يحتوي على:

- **المعمارية** المتوافقة مع Hugging Face `transformers` (`ArabicLLMForCausalLM`) بنفس مفاتيح أوزان التدريب.
- **المُدقِّق العروضي المستقل** (`verifier.py`) — 16 بحرًا، بدون اعتماديات ثقيلة.
- **خط التوليد المتشعّب (Branched)** المُستعمل في تجربة الـ100 طلب، وخط تمديد القصائد متعددة الأبيات، والتوليد الخام، و**preset إعدادات التطبيق المحلي** (`runtime_config.json`).
- **فلاتر صارمة بعد التحقق افتراضيًا** لمنع **الإقواء** (توحيد حركة الروي/المجرى) و**الإيطاء** (عدم تكرار كلمة القافية) وثبات **هاء الوصل**، بدل الاكتفاء بعقوبات في إعادة الترتيب.
- **بدون معجم مرفق**: لا توجد قائمة `arabic_lexicon.txt` في الحزمة؛ يمكن تمرير معجم خارجي صريح اختياري عبر `--use-lexicon --lexicon-path ...` أو متغير البيئة `ARABIC_LEXICON_PATH`.
- **ArudBench-OOD** (400 مهمة مختومة) ونتائج المكوّنات والنتائج الخام لتجربة البحث المتفرع.
- **سكربتات التدريب وإعداد البيانات والفلترة والمُرمِّز** (منقّحة المسارات) ووصفة التدريب الكاملة في [`TRAINING_RECIPE.md`](TRAINING_RECIPE.md).
- **مصدر التطبيق المحلي ثلاثي الأوضاع** (`app/`: شعر/شات/base) بدون أوزان أو ثنائيات أو معجم.
- **CLI** واختبارات `pytest`.

> **الترخيص:** الكود تحت **AGPL-3.0-or-later** (انظر `LICENSE`)، والأوزان وملفات التقييم والمُرمِّز والتوثيق تحت **CC-BY-NC-SA-4.0** — التفصيل في جدول [الترخيص](#الترخيص) وملف `NOTICE`. لا تُنشر الأوزان أو البيانات الخام في حزمة الكود هذه.
>
> **ملخص سريع:** النموذج الخام لا يلتزم بالوزن/القافية بشكل موثوق؛ البروتوكول المتشعّب (عينات + مُدقِّق مستقل + إعادة ترتيب) هو ما يرفع الالتزام العروضي. أقصى قيد حالي هو **المعنى**، ولا تُعتمد ادعاءات دينية/تراثية/تاريخية مولَّدة. راجع [القيود](#القيود) و[النتائج](#النتائج-والتحقق).

---

## أمثلة حقيقية من التطبيق المحلي

دي لقطات فعلية من تشغيل صعلوك محليًا، من غير انتقاء تجميلي:

**شعر — بحر الطويل، روي الميم، 4 أبيات:**

![مثال شعر](assets/examples/poetry-tawil.png)

**شات — رد على «اهلا» بقائمة أكلات رمضانية:**

![مثال شات](assets/examples/chat-foods.png)

**Base — إكمال على أسلوب الخطب من «اذكركم ونفسي بتقوى الله»:**

![مثال Base](assets/examples/base-sermon.png)

### بصراحة: حلو تبني فوقه، بس الـIQ بتاعه بالسالب

اللي صعلوك كويس فيه هو **الشكل والأسلوب**: عربي مشكول، صيغة قصيدة عمودية، نَفَس خطب وتراث، وردود شات منظمة الشكل. ده لأنه اتدرّب من الصفر على عربي وشعر وخطب، فاللغة والأسلوب هما عضلته.

اللي هو وحش فيه هو **الفهم**: المعنى بيتلخبط، والحقائق بتتألف، والمنطق ضعيف، والتكرار بيظهر. بصراحة كده، ذكاؤه العام ضعيف جدًا — الـIQ بتاعه بالسالب مقارنة بأي نموذج حديث، وما ينفعش تعتمد عليه في معلومة أو فتوى أو خبر. هو 127M معامل بس، اتعمل بميزانية صغيرة جدًا، وده سقفه الحالي.

قيمته الحقيقية إنه **قاعدة صغيرة مفتوحة تقدر تبني فوقها نوعًا ما**: تكمل تدريبه على بيانات أنضف، أو تخصّصه في مجال ضيق، أو تدرس إزاي نموذج عربي بيتبني من الصفر — التوكنايزر والمدقق العروضي وبروتوكول التوليد المتشعّب ووصفة التدريب كلها هنا ومفتوحة. اعتبره حجر أساس صغير، مش مساعد ذكي.

---

## التركيب

```bash
git clone https://github.com/Abdulrahman-khyry/saaluk.git
cd saaluk
pip install -e .            # أو: pip install -r requirements.txt ثم استخدم PYTHONPATH=src
```

المتطلبات: Python ≥ 3.10، `torch>=2.1`، `transformers>=4.44`، `tokenizers>=0.19`، `safetensors>=0.4`.

### أوزان النموذج (في حزمة Hugging Face المنفصلة)

الأوزان منشورة في حزمة Hugging Face المنفصلة `alucardx2010/saaluk`، في مجلدات مستقلة
`poetry/` و`base/` و`chat/`، كل مجلد فيه `model.safetensors` بصيغة bf16 مع
`config.json` وكود المعمارية والمُرمِّز و`generation_config.json`، محوّلة من نقاط
التفتيش الأصلية:

| المجلد | نقطة التفتيش الأصلية | الاستخدام |
|---|---|---|
| `poetry/` | `v25_phase3_ep2.pt` | الشعر (المستوى الرئيسي) |
| `base/` | `v25_phase2_r2_end.pt` | إكمال نصي خام قبل Chat SFT |
| `chat/` | `v25_chat_v2_ep3.pt` | محادثة عربية عامة وأسئلة وأجوبة |

```bash
# مثال: تنزيل مجلد الشعر فقط
hf download alucardx2010/saaluk --include "poetry/*" --local-dir models/saaluk
# سيصبح المسار: models/saaluk/poetry
```

> تم اختبار التحميل والتوليد وKV-cache على `transformers 5.27.1` + `tokenizers 0.23.3` وعلى `transformers 4.57.3` + `tokenizers 0.22.1` (مع `torch 2.16.0+cpu`، Python 3.12، Windows). مسار توافق مع `transformers` 4.44–4.55 موجود في `load_model_and_tokenizer` (يستخدم `torch_dtype` بدل `dtype`)، لكنه غير مُختبَر مباشرة.

---

## البدء السريع (CLI)

### 0) استخدامه كـ MCP Server وPlugin لأي نموذج AI (Claude / Cursor / Antigravity / Gemini CLI — بدون أوزان أو torch)

يمكنك ربط **محرك الخليل v3 + مدقق النحو والصرف والتشكيل** مباشرة بأي وكيل ذكاء اصطناعي عبر بروتوكول MCP القياسي (`src/arabic_poetry/mcp_server.py`) أو حزمة البلاجن الجاهزة (`plugins/saaluk-arud/`) بدون أي اعتماديات خارجية:

```json
{
  "mcpServers": {
    "saaluk-arud-mcp": {
      "command": "python",
      "args": ["-m", "arabic_poetry.mcp_server"],
      "env": { "PYTHONUTF8": "1" }
    }
  }
}
```

يوفّر 6 أدوات (`verify_bayt`, `verify_poem`, `scan_hemistich`, `diagnose_and_guide_repair`, `audit_nahw_and_sarf`, `list_meters_and_rules`) وبرومبتين لتأليف وإصلاح الشعر ومرجعين للبحور وقواعد النحو والصرف. راجع [`plugins/saaluk-arud/README.md`](plugins/saaluk-arud/README.md).

### 1) التحقق العروضي (بدون نموذج أو GPU)

```bash
arabic-poetry verify \
  --sadr "قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ" \
  --ajuz "بِسِقْطِ اللِّوَى بَيْنَ الدَّخُولِ فَحَوْمَلِ" \
  --meter tawil --rawi ل
```

ناتج مختصر:

```
البحر المكتشف: الطويل (tawil)
البحر المطلوب: tawil → مطابق ✓
التفعيلات (الصدر): فَعُولُنْ | مَفَاعِيلُنْ | فَعُولُنْ | مَفَاعِلُ
...
النتيجة: مقبول ✓
```

أضف `--json` للحصول على المخرجات كاملة (الأوزان المقطعية، التفعيلات، الردف، مسافة التعديل...).

### 2) التوليد

```bash
# أ) توليد خام (عيّنة واحدة مباشرة من نموذج الشعر — الوزن غير مضمون)
arabic-poetry generate --model models/saaluk/poetry \
  --meter tawil --rawi م --mode raw --num-samples 2 --max-new-tokens 48 --seed 1

# ب) بيت واحد بالبروتوكول المرجعي (BranchedConfig الافتراضي: batch 32، 4 دفعات صدور، دفعتين عجز)
arabic-poetry generate --model models/saaluk/poetry \
  --meter kamil --rawi م --mode branched --seed 23

# ب-2) بإعدادات التطبيق المحلي الفعلية (6 دفعات صدور، 3 أعجاز لكل صدر؛ batch 32 على CUDA / 16 على CPU)
arabic-poetry generate --model models/saaluk/poetry \
  --meter kamil --rawi م --mode branched --seed 23 \
  --batch-size 32 --max-sadr-loops 6 --max-ajuz-loops 3

# ج) قصيدة متعددة الأبيات (افتراضيًا حتى 4 أبيات؛ قافية موحدة، بلا إقواء/إيطاء، مع ثبات هاء الوصل)
arabic-poetry generate --model models/saaluk/poetry \
  --meter basit --rawi ب --mode poem --num-bayts 4 --seed 7

# د) اختياريًا فقط: تفعيل معجم خارجي صريح (لا يوجد معجم مرفق)
ARABIC_LEXICON_PATH=/path/to/wordlist.txt arabic-poetry generate \
  --model models/saaluk/poetry --meter kamil --rawi م --mode branched \
  --use-lexicon --lexicon-path /path/to/wordlist.txt --seed 23
```

خيارات البروتوكول الافتراضية: `--batch-size 32 --max-sadr-loops 4 --max-good-sadrs 4 --max-ajuz-loops 2 --max-candidates 6 --max-new-tokens 24 --temperature 0.85 --top-p 0.95 --device auto --dtype auto --json`. الفلاتر الصارمة **مفعّلة افتراضيًا** (`--strict-rhyme`)؛ الخيار `--no-strict-rhyme` هو وضع توافق قديم يحوّل الإقواء إلى عقوبة ترتيب فقط ولا يُنصح به.

> على CPU: `--dtype auto` يحمّل النموذج fp32 تلقائيًا (أسرع من bf16 على المعالج)، ولمحاكاة إعدادات التطبيق على CPU استخدم `--batch-size 16 --max-sadr-loops 6 --max-ajuz-loops 3`. على GPU: bf16 + `--batch-size 32` (الافتراضي) مع 6/3 لإعدادات التطبيق أو 4/2 للبروتوكول المرجعي. `generate_raw` افتراضيه 0.85/0.95، وهو توليد خام مباشر من نسخة الشعر نفسها وليس وضع `base` في التطبيق.

### 3) إعادة تشغيل تجربة الـ100 طلب

```bash
# الافتراضي في هذا الإصدار: بدون معجم
arabic-poetry benchmark --model models/saaluk/poetry \
  --n-prompts 100 --seed 23 --batch-size 32 --out benchmark_no_lexicon.json

# معجم خارجي اختياري فقط
arabic-poetry benchmark --model models/saaluk/poetry \
  --n-prompts 100 --seed 23 --batch-size 32 --use-lexicon \
  --lexicon-path /path/to/wordlist.txt --out benchmark_external_lexicon.json
```

`benchmark` يسحب 100 توليفة `(بحر، روي)` عشوائية بنفس بذرة الأصل (23) ويعيد لكل طلب: البيت المختار، عدد الصدور الصالحة، عدد المحاولات، إلخ. **لم نُعِد تشغيل تجربة الـ100 طلب الكاملة أثناء التجهيز على CPU**؛ النتائج المحفوظة من المؤلف موجودة خامًا في `eval/results/branched_results.json` وأُعيد التحقق منها آليًا (200/200).

---

## الاستخدام من Python

```python
from arabic_poetry.generation import (
    load_model_and_tokenizer, generate_branched_bayt, generate_poem,
    BranchedConfig, app_runtime_branched_config,
)

model, tokenizer = load_model_and_tokenizer(
    "models/saaluk/poetry", device="auto", dtype="auto"
)

# البروتوكول المرجعي: BranchedConfig() = 4 صدور/2 عجز/batch 32، بدون معجم افتراضيًا
res = generate_branched_bayt(model, tokenizer, meter="kamil", rawi="م", seed=23)
print(res.found)          # "صدر  عجز" أو None
print(res.candidates)     # كل المرشحات التي اجتازت الفلترة
print(res.scores)         # logprob - rep_penalty لكل مرشح

# قصيدة متعددة الأبيات: strict_rhyme=True افتراضيًا => رفض صارم للإقواء والإيطاء وهاء الوصل
poem = generate_poem(model, tokenizer, meter="basit", rawi="ب", num_bayts=4, seed=7)
for bayt in poem["bayts"]:
    print(bayt)

# إعدادات التطبيق المحلي (6 دفعات صدور، 3 أعجاز، batch 32 على CUDA / 16 على CPU):
app_cfg = app_runtime_branched_config("cuda")
poem_app = generate_poem(model, tokenizer, meter="basit", rawi="ب", num_bayts=4,
                         config=app_cfg, seed=7, strict_rhyme=True)
```

> `BranchedConfig.use_lexicon` افتراضيه `False`. إذا أردت فلترة معجمية اختيارية مرّر `Lexicon(path)` مع `use_lexicon=True` أو استخدم `ARABIC_LEXICON_PATH` مع CLI؛ لا يوجد معجم داخل الحزمة.

### التحقق العروضي مباشرة

```python
from arabic_poetry.verifier import ArudVerifier

v = ArudVerifier()
r = v.evaluate_bayt(
    "وَلَقَدْ ذَكَرْتُكِ وَالرِّمَاحُ نَوَاهِلٌ",
    "مِنِّي وَبِيضُ الْهِنْدِ تَقْطُرُ مِنْ دَمِي",
    target_meter="kamil",
)
print(r.valid, r.detected_meter, r.detected_meter_ar, r.rawi, r.sadr_tafail, r.ajuz_tafail)
```

### استخدام النموذج عبر `transformers` مباشرة

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("models/saaluk/poetry", trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    "models/saaluk/poetry", trust_remote_code=True, dtype="auto"
)
ids = tok("<|bahr:tawil|> <|rawi:م|>\n", return_tensors="pt", add_special_tokens=False).input_ids
out = model.generate(ids, max_new_tokens=24, do_sample=True, temperature=0.85, top_p=0.95)
print(tok.decode(out[0], skip_special_tokens=True))
```

---

## صيغة التدريب والتوليد

```
<|bahr:{meter}|> <|rawi:{rawi}|>\n{sadr}  {ajuz}\n{sadr}  {ajuz}\n...
```

- بين الصدر والعجز **مسافتان** (`"  "`)، وبين الأبيات `\n`.
- البحور المدعومة في البروتوكول (10): `tawil, kamil, basit, wafir, mutaqarib, madid, hazaj, ramal, khafif, rajaz`.
- حروف الروي (12): `م ب ر ل ن د ق ع س ت ح ف`.
- `<|bahr:tawil|>` توكن خاص واحد، أما `<|rawi:م|>` فهو **نص عربي عادي** وليس توكنًا خاصًا — كما في التدريب. لا تفكّ الترميز بـ `skip_special_tokens=True` إذا أردت إبقاء وسم البحر.
- المفردات 36,864: 32,768 أساسية + 4,096 جديدة (96 توكن خاص + 652 حرف-ذري + 3,348 مقطعًا عروضيًا).
- روادم صيغة القصيدة متعددة الأبيات: نفس الترويسة ثم أبيات مفصولة بـ`\n` حتى 1,024 توكن سياق.

---

## البروتوكول المتشعّب (Branched)

> إعدادات `BranchedConfig` الافتراضية هي **البروتوكول المرجعي** (`src/arabic_poetry/generation.py`: 4 دفعات صدور، دفعتين عجز، batch 32). التطبيق المحلي يستخدم بحثًا أوسع (6 دفعات صدور، 3 دفعات عجز لكل صدر) مع فلاتر صارمة بعد التحقق.

لكل طلب `(بحر، روي)`:

1. **توليد الصدور**: دفعات (batch 32، حتى 4 دفعات، 24 توكنًا جديدًا كحد أقصى، إيقاف عند `"  "` أو `\n`، حرارة 0.85، top-p 0.95).
2. **فلترة الصدور**: ≥ كلمتين، خالٍ من `<|`، (اختياريًا) معجم خارجي، ثم `closest_meter_distance == 0` عبر المُدقِّق المستقل. يُجمع حتى 4 صدور مختلفة.
3. **تشعيب الأعجاز**: لكل صدر، حتى دفعتين × 32 عجزًا بعد `context + sadr + "  "`، مع اشتراط: ≥ كلمتين، خالٍ من `<|`، ليس مساويًا للصدر، اجتياز المعجم إن كان مفعّلًا، `split_ok` (عدم قطع كلمة/أداة عند الحد)، ثم `evaluate_bayt(sadr, ajuz, target_meter=meter)` يعيد `valid and detected_meter == meter and rawi == rawi`. يُجمع حتى 6 مرشحين.
4. **إعادة الترتيب**: `mean token logprob(prompt + bayt) − rep_penalty`؛ الاختيار للأعلى. في وضع القصيدة تُضاف عقوبات لتكرار الكلمات بين الأبيات وتكرار قافية سابقة.
5. **فلاتر ما بعد التحقق (صارمة افتراضيًا في وضع القصيدة):**
   - **الإقواء:** حركة الروي/المجرى (`rawi_haraka`) يجب أن تطابق حركة أول بيت مقبول؛ يُرفض المرشح المخالف بدل ترتيبه.
   - **الإيطاء:** كلمة القافية المطبَّعة (`norm_word`) لا تتكرر داخل القصيدة.
   - **هاء الوصل:** ثبات نمط هاء الضمير في القافية عبر الأبيات.

`strict_rhyme=False` (أو `--no-strict-rhyme`) هو خيار توافق قديم يحوّل الإقواء إلى عقوبة ترتيب (وزن 1.5) بدل الرفض؛ لا يُستخدم افتراضيًا.

---

## إعدادات التشغيل الفعلية (التطبيق المحلي ثلاثي الأوضاع)

مطابقة للنسخة الآلية في `runtime_config.json`:

| الوضع | نقطة التفتيش | الوظيفة | القالب/البرومبت | أبرز الإعدادات |
|---|---|---|---|---|
| **شعر** | `v25_phase3_ep2.pt` | قصيدة موزونة مقفاة مشكّلة | `<|bahr:{meter}|> <|rawi:{rawi}|>\n` ثم `صدر  عجز` بأبيات مفصولة بـ`\n` | بحث متفرع: **6 دفعات صدور، 3 دفعات عجز لكل صدر**، batch **32 على CUDA / 16 على CPU**، 24 توكنًا لكل شطر، temp 0.85، top-p 0.95، **بدون معجم**، تحقق عروضي + فلاتر صارمة إقواء/إيطاء/هاء وصل + إعادة ترتيب logprob − عقوبة تكرار |
| **شات** | `v25_chat_v2_ep3.pt` (اختياري) | محادثة عربية عامة وأسئلة وأجوبة | `[36780] + encode("\n" + النص + "\n") + [36782] + encode("\n")` | توليد ثابت: temp 0.5، top-p 0.85، top-k 40، repetition_penalty 1.12 على آخر 128 توكن، منع تكرار 4-gram داخل الرد فقط؛ افتراضي 256 توكن للمحرك (16–512)، رد واحد بلا سياق متعدد الأدوار |
| **base** | `v25_phase2_r2_end.pt` (اختياري) | إكمال نصي خام للبرومبت كما هو | النص نفسه بلا ترويسة | temp 0.85، top-p 0.95، افتراضي 180 توكن للمحرك (16–512)، بلا معجم/تحقق/فلاتر/عقوبة تكرار، توقف عند EOS أو الحد الأقصى |

- **الجهاز والدقة:** `auto` → CUDA إن وُجدت وإلا CPU. على CUDA: bf16 إن دعمها الكارت وإلا fp16؛ على CPU: fp32. النسختان الاختياريتان (شات/base) تُحمّلان كسولًا عند أول استخدام على نفس الجهاز والدقة، والثلاثة يستخدمون KV-cache.
- **قيم إعدادات التوليد في مجلدات Hugging Face:** `poetry/generation_config.json` (0.85/0.95)، `chat/generation_config.json` (temp 0.5، top-p 0.85، top-k 40، repetition_penalty 1.12، no_repeat_ngram_size 4، max_new_tokens 200)، `base/generation_config.json` (`do_sample=true`، temp 0.8، top-p 0.9، repetition_penalty 1.08). هذه قيم نداء `generate()` المباشر في HF وتختلف عن افتراضات التطبيق في الشات/base كما هو موضح في `runtime_config.json` و`TRAINING_RECIPE.md`.
- **قيم مسجّلة داخل نقاط التفتيش:** شعر: step 514، `val_sft_loss=2.497725`؛ شات v2: step 1647، `val_sft_loss=2.625385`؛ base: step 514، `val_loss=3.653783` و`m2_val_loss=2.508793`.
- **تنبيه تسمية:** `generate_raw` في الحزمة هو **توليد خام مباشر من نسخة الشعر**، وليس وضع **base** في التطبيق.

---

## النتائج والتحقق

### مُتحقَّق منه في التغليف (ملفات JSON في `eval/results/` + اختبارات)

| المكوّن | النتيجة |
|---|---|
| اختبارات المُرمِّز (9) | كلها PASS؛ استرجاع 392/392؛ Byte-Fallback = 0؛ خصوبة الشعر المشكول 2.8911 توكن/كلمة مقابل 6.8626 لـ v2؛ 27.12 توكن/بيت مقابل 64.37؛ النثر غير المشكول مطابق 100% لـ v2؛ الروي 105/105 |
| المُدقِّق العروضي المستقل (النسخة المُصلَّبة الحالية في CI) | وضعان: **الوضع الخليلي الكامل** (`allow_rare_zihafat=True`، يشمل الزحافات النادرة كالشكل وكف مستفعِ لُ والخبل والوقص والخزل) و**الوضع الصارم للتوليد** (`allow_rare_zihafat=False`، المجموعة القياسية المستعملة في التوليد وDPO). الاختبارات المضمَّنة في المستودع والـ CI: `test_verifier_redteam.py` (**100/100** بيت كلاسيكي على 16 بحرًا + **50/50** هجوم بيت واحد + **6/6** هجمات قصائد + **6/6** اختبارات الزحافات النادرة) و`test_fluency.py` (فحص النحو والتشكيل بدقة **100/100** على الأبيات الكلاسيكية). الزمن المقاس حاليًا على CPU: **~1.0–1.5 مللي ثانية/بيت** (مقارنةً بـ 0.2–0.279 مللي في بنشمارك التغليف التاريخي الأقدم `verifier_benchmark_results.json`: 227 حالة، 187/187 صحيح و39/40 مكسور) |
| ArudBench-OOD | 400 مهمة (80/80/100/60/80)، 64 شاعرًا محجوبًا، قافيتا ظ/ض محجوبتان، 7/7 بصمات SHA-256 صحيحة، PASS لبناء المجموعة وLeakageGuard |
| أوزان v2.5 | 127,424,256 معامل فريد؛ لا NaN/Inf؛ تطابق كامل للمفاتيح والأشكال؛ `emb.weight`/`lm_head.weight` مرتبطان؛ إعادة حساب `val_sft_loss` = 2.4975–2.4985 مقابل 2.4977 المسجّلة |
| تصدير bf16 + KV-cache | تطابق top-1 = 100% مع الأصل fp32 على مِسبار ثابت (متوسط فرق اللوغاريتمات 0.033)؛ KV-cache يطابق الاستدلال الكامل بفارق ~2e-6 في fp32 |
| نتائج البحث المتفرع المحفوظة (`branched_results.json`) | لقطة v2.5 التاريخية المحفوظة (200 طلب، محمية بـ SHA-256): اجتازت **200/200** على المُدقِّق الأصلي وقت التغليف؛ وتحت القواعد الخليلية المُشدَّدة الحالية (`test_branched_results.py`) يجتاز **182/200** في الوضع القديم، و**108/200** في الوضع الخليلي الكامل، و**105/200** في وضع التوليد الصارم (مع بقاء الروي 200/200) |

### النتائج الخام للبحث المتفرع (author-reported, raw saved results)

- **v2.5 البروتوكول المتشعّب v3 مع المعجم: 100/100** (محفوظ خامًا في `eval/results/branched_results.json` قسم `lex`).
- **v2.5 البروتوكول المتشعّب v3 بدون المعجم: 100/100** (القسم `none`).
- 100/100 تعني: **نجاح البروتوكول في إيجاد بيت واحد على الأقل يجتاز المُدقِّق والفلترة** من بين عدة محاولات، وليس أن النموذج يولّد بيتًا صحيحًا من المحاولة الأولى.
- `branched_results.json` هو السجل الخام لكل طلب (الحقول: `meter`, `rawi`, `found`, `good_sadrs`, `sadr_tries`, `ajuz_tries`)، و`branched_results_summary.json` يوثّق SHA-256 والإحصاءات وقاعدة إعادة التحقق. أقصى `sadr_tries = 128` و`good_sadrs ≤ 4` يوافقان إعدادات البروتوكول المرجعي (4/2، batch 32).
- النتائج لم تُعَد توليدها أثناء التغليف؛ أُعيد التحقق من النصوص المحفوظة فقط. استخدم `arabic-poetry benchmark` على GPU لإعادة التشغيل.

### أرقام أخرى مبلَّغة من المؤلف (بدون سجلات خام في الأرشيف)

| التجربة | النتيجة |
|---|---|
| نقطة تفتيش أقدم — المتشعّب مع/بدون معجم | 75/100 و72/100 |
| Best-of-N (قبل/بعد تحسينات) | 46 → 51 من 100 |
| النموذج الأساس v2 (قبل v2.5) | `val_bpb = 0.6962`، BLiMP-50 = 86% |
| التوليد المباشر بالوزن (CPT قديم) | ~11% |

---

## البيانات والتدريب (شفافية المصادر)

الوصفة التفصيلية الكاملة — الجداول، الخسائر، بيئة التشغيل، الدروس المستفادة، والفجوات الموثقة — في [`TRAINING_RECIPE.md`](TRAINING_RECIPE.md). ملخص:

- **v2 (الأساس):** ~2.017 مليار توكن، مُرمِّز 32k. تضمّن التيار الأساسي (1.818 مليار توكن) 26,787,550 توكن (1.47%) من `sboughorbel/tinystories_dataset_arabic` — قصص TinyStories الإنجليزية المولّدة بـGPT-3.5/GPT-4 والمترجمة آليًا إلى العربية — بينما كان نصيبها صفرًا في الـcooldown ومراحل v2.5 اللاحقة.
- **v2.5 المرحلة 1 (Continued Pretraining):** 500,000,000 توكن من خليط 「one-billion-mix」 (FineWeb2 140M، Abu El-Khair 60M، ويكيبيديا 50M، تراث 100M، نثر أدبي مشكول 75M، شروح/معاجم/نحو 40M، شعر متحقق 35M) بعد توسيع المفردات 32,768 → 36,864؛ 1,907 خطوة، A100، ذروة LR 1.5e-4 → 20% cosine. الخسائر المسجلة: STEP0 4.7301، 100m 3.6999، 250m 3.6340، و500m النهائية عند الخطوة 1907 هي 3.6051 (`3.605135597288609`). مدة التدريب 6,021 ثانية على A100-SXM4-40GB.
- **v2.5 المرحلة 2 (Mid-training):** 67,812,714 توكن (شعر 35.4M 52.3%، نثر 19.8M 29.1%، نصوص حديثة (modern replay) 7.2M 10.6%، أدب/شروح 5.5M 8.0%)، دورتان بخلط عشوائي (بذور 42 و1337)، LR 5e-5 → 5e-6. على A100 في 514 خطوة / 1,640 ثانية. بوابات التحقق (عام/m2): STEP0 ‏3.6051/2.6898، r1_end ‏3.6464/2.5396، r2_half ‏3.6525/2.5181، r2_end ‏3.6538/2.5088 (المسجلة في `v25_phase2_r2_end.pt`: `val_loss=3.653783`، `m2_val_loss=2.508793`)؛ بوابة r1_half غير مسجلة. ملحوظة: حساب السكربت يعطي 512 خطوة لدورتين بينما نقطة التفتيش مسجلة عند 514 — الفرق موثق كما هو دون سبب مؤكد.
- **v2.5 المرحلة 3 (Poetry SFT):** 16,449 مثال تدريب / 2,034,512 توكن و332 تحقق / 41,352 توكن (مقاطع شعر نخبة مشكول فقط؛ أُزيلت أزواج «المعنى» النهائية وصُعّد شعر الجاهلية 2× في التدريب فقط)، سياق 512، micro 16 × accum 4، دورتان = 514 خطوة، dynamic padding، LR 1.2e-5 → 1.5e-6. خسائر التحقق: ep1 ‏2.5196، ep2_half ‏2.5053، والنهائية في `v25_phase3_ep2.pt` عند step 514 هي `val_sft_loss=2.497725`؛ STEP0 وep1_half غير مسجلتين، ونوع الهاردوير غير مسجل.
- **Chat SFT v1/v2:** سكربت v1 مستعاد (إعدادات مشابهة للمرحلة 3)؛ v2 رفع معدل التعلم ونظّف بيانات المحادثة. فقط بيانات `v25_chat_v2_ep3.pt` محفوظة (step 1647، `val_sft_loss=2.625385`)؛ سكربت v2 وتفاصيل LR/التنظيف غير مسجلة في الأرشيف.
- **الدروس:** رفع LR + تنظيف البيانات في Chat v2 مقابل v1؛ تكرار/ركود بيانات المرحلة 1 أدى إلى بطء تقدم التحقق؛ الشعر الخام أحادي المحاولة أضعف بكثير من البحث المتفرع + المُدقِّق + إعادة الترتيب؛ حدود المعنى في نموذج 127M؛ ولا تُعتمد الادعاءات الدينية/التراثية المولَّدة.

### المصادر والتراخيص (لا تُنشر البيانات الخام)

| المصدر | الاستخدام | حالة الترخيص المعلنة | مضمّن هنا؟ |
|---|---|---|---|
| `HuggingFaceFW/fineweb-2` (`arb_Arab`) | نثر عربي حديث، 140M في المرحلة 1 | ODC-BY | لا |
| `wikimedia/wikipedia` (`20231101.ar`) | موسوعة، 50M | CC-BY-SA-3.0 + GFDL | لا |
| `MoMonir/shamela_books_text_full` | تراث وكتب ضمن 100M | وسم تصريحي متساهل على البطاقة، لكن حقوق النصوص الأصلية تختلف/غير واضحة | لا |
| `Abdou/arabic-tashkeel-dataset` | نص مشكول ضمن المرحلة 1 | MIT على البطاقة (وتوجد أصول مختلطة في الشرائح المشتقة) | لا |
| `arbml/Ashaar` | الشعر والتحقق | **غير معلن** على البطاقة | لا |
| `MohamedRashad/arabic-billion-words` (Abu El-Khair) | أخبار، 60M | **غير معلن** على البطاقة | لا |
| `Bayanat-Labs/open-arabic-books` (Hindawi) | نثر أدبي مشكّل آليًا (اختياري) | شروط كتب هنداوي؛ حقوق إعادة التوزيع غير واضحة | لا |
| `ahmadsy/tashkeel-nano-1p1m` | نموذج تشكيل مستخدم في `diacritize_hindawi.py` | راجع بطاقة المصدر | لا |
| `sboughorbel/tinystories_dataset_arabic` | قصص TinyStories مترجمة آليًا إلى العربية؛ **دخلت في التدريب الأساسي v2 فقط**: 26,787,550 توكن (1.47% من التيار الأساسي؛ 0 في الـcooldown ومراحل v2.5) | غير معلن | لا |
| `arabic_lexicon.txt` (777,848 كلمة) | فلترة معجمية قديمة اختيارية | المصدر/الترخيص غير موثقين | **لا — أُزيل نهائيًا؛ معجم خارجي اختياري فقط** |

جميع النصوص الخام وملفات `.bin` وملفات SFT ومجموعات التحقق والمعاجم **غير مرفقة**. السكربتات تذكر المصادر فقط؛ احصل عليها من مزوّديها الأصليين والتزم بشروطهم.

---

## بنية المستودع

```
saaluk/
├── README.md
├── TRAINING_RECIPE.md           # وصفة التدريب الكاملة + الدروس + الفجوات
├── LICENSE                     # AGPL-3.0-or-later (نص رسمي كامل)
├── CITATION.cff
├── NOTICE                       # نطاق التراخيص + نسب مصادر البيانات
├── pyproject.toml / requirements.txt / requirements-scripts.txt
├── .github/workflows/tests.yml  # CI خفيف: مدقق/مرمز/نتائج بدون torch
├── runtime_config.json         # إعدادات تشغيل النسخ الثلاث (شعر/شات/base) + فروق HF
├── src/arabic_poetry/
│   ├── configuration_arabic_llm.py
│   ├── modeling_arabic_llm.py  # ArabicLLMForCausalLM (متوافق مع transformers + generate + KV-cache)
│   ├── verifier.py             # المُدقِّق العروضي المستقل (16 بحرًا)
│   ├── lexicon.py              # دعم معجم خارجي اختياري فقط (لا ملف مرفق)
│   ├── normalizer.py           # التطبيع القانوني للمُرمِّز
│   ├── generation.py           # توليد خام + متشعّب + قصيدة + benchmark + فلاتر صارمة
│   ├── cli.py                  # arabic-poetry verify|generate|benchmark|info
│   └── py.typed
├── tokenizer/
│   ├── tokenizer.json          # مُرمِّز shair-hybrid-36k
│   └── tokenizer_config.json
├── scripts/
│   ├── README.md               # شرح السكربتات والمتغيرات
│   ├── convert_checkpoint.py   # تحويل v25_phase3_ep2.pt → مجلد Hugging Face
│   ├── training/               # phase1/phase2/phase3 + chat_sft_v1 + model_utils
│   ├── data_prep/              # بناء الخلائط، التنظيف، الفلترة، التشكيل، التحقق، SFT
│   └── tokenizer/              # build_tokenizer.py, normalizer.py, embedding_init_plan.py, vocab_manifest.json
├── app/                        # مصدر التطبيق المحلي ثلاثي الأوضاع (منقّح؛ بدون أوزان/معجم/ثنائيات)
├── examples/                   # أمثلة تشغيل قصيرة
├── eval/
│   ├── arudbench_ood/          # المجموعة المختومة + evaluator.py + leakage_guard.py
│   └── results/                # نتائج المكوّنات + branched_results.json + ملخص التحقق
└── tests/                      # pytest (المُدقِّق والمعجم الخارجي والمُرمِّز والنتائج؛ النموذج عند ضبط ARABIC_POETRY_MODEL)
```

---

## الاختبارات

```bash
pip install -e ".[dev]"
pytest                                      # اختبارات بدون أوزان: المُدقِّق + المعجم + المُرمِّز + النتائج
# مع اختبارات النموذج والتوليد (تحتاج أوزانًا محلية):
ARABIC_POETRY_MODEL=models/saaluk/poetry pytest
```

على PowerShell: `$env:ARABIC_POETRY_MODEL="models/saaluk/poetry"; pytest`. الحالة الحالية للاختبارات بدون أوزان: **31 نجحت و8 تخطّت** (تشمل اختبارَي التحقق من `branched_results.json` وبصمته وإعادة التحقق 200/200). الـCI في `.github/workflows/tests.yml` يشغّل اختبارات المدقق والمُرمِّز والمعجم والمعيار والنتائج فقط بـ`pytest`+`tokenizers` دون torch؛ اختبارا النموذج والتوليد يحتاجان torch (والتوليد يحتاج أوزانًا محلية) فيُشغَّلان محليًا.

---

## تحويل نقطة تفتيش التدريب الأصلية

إذا كانت لديك `v25_phase3_ep2.pt` (قاموس `{"model", "step", "val_sft_loss"}`، fp32، مع `lm_head.weight` مرتبط):

```bash
python scripts/convert_checkpoint.py \
  --checkpoint /path/to/v25_phase3_ep2.pt \
  --output-dir /path/to/saaluk/poetry
```

يفحص السكربت المفاتيح والأشكال والقيم اللانهائية والارتباط، يحذف `lm_head.weight` المكرر (لأنه مرتبط بـ `emb.weight`)، يحوّل إلى bf16 (أو `--dtype fp32`)، ويكتب `model.safetensors` مع بيانات وصفية (الخطوة، الخسارة، SHA-256 للمصدر) و`config.json`. ثم انسخ `tokenizer.json` و`tokenizer_config.json` و`configuration_arabic_llm.py` و`modeling_arabic_llm.py` (و`generation_config.json` المناسب) إلى مجلد الخرج.

المعمارية (مفاتيح state_dict):

```
emb.weight                          (36864, 768)  ← مرتبط مع lm_head.weight
blocks.{0..13}.norm1.weight         (768,)
blocks.{0..13}.attn.qkv.weight      (2304, 768)   # Q,K,V مدمج
blocks.{0..13}.attn.o_proj.weight   (768, 768)
blocks.{0..13}.norm2.weight         (768,)
blocks.{0..13}.mlp.w_gate_up.weight (4096, 768)   # gate + up مدمج (SwiGLU)
blocks.{0..13}.mlp.w_down.weight    (768, 2048)
norm.weight                         (768,)
```

---

## القيود

- **المعنى والترابط الدلالي** هو الحد الأقصى الحالي؛ الوزن الصحيح لا يعني بيتًا جيد المعنى.
- التوليد الخام غير موثوق عروضيًا؛ استخدم البروتوكول المتشعّب مع المُدقِّق.
- **الحفظ:** قد يعيد النموذج أبياتًا/أشطرًا من الشعر الكلاسيكي؛ افحص الاقتباسات. (قابلية الاستعادة منخفضة لأن النموذج صغير، لكن لا توجد ضمانات.)
- النطاق: الشعر الكلاسيكي المشكول بالكامل، 10 بحور و12 رويًا في البروتوكول؛ ليس للنثر غير المشكول أو اللهجات أو الشعر الحر/النبطي.
- سياق 1,024 توكن. ليس أداة معرفة واقعية ولا يُستخدم للفتوى/الطب/القانون.
- **تنبيه صريح:** قد يولّد النموذج ادعاءات دينية أو تراثية أو تاريخية غير صحيحة أو أحاديث/نقولًا ملفقة؛ لا تعتمد عليها ولا تنسبها لمصادرها دون تحقق بشري.
- نسخة الشات 127M قد تخطئ في الحقائق أو تكرر أو تخرج عن الموضوع؛ إعدادات التكرار تقلل التكرار ولا تمنعه.
- الأوزان المنشورة على Hugging Face تحت **CC-BY-NC-SA-4.0** (غير تجاري، المشاركة بالمثل، مع الإسناد)؛ الكود تحت **AGPL-3.0-or-later**. راجع حقوق المصادر أعلاه قبل أي استخدام تجاري.

---

## الترخيص

| الجزء | الرخصة |
|---|---|
| الكود: `src/` و`app/` و`scripts/` و`tests/` و`examples/` | **AGPL-3.0-or-later** — النص الرسمي الكامل في `LICENSE` |
| التقييم والمعيار: `eval/` (ArudBench-OOD ونتائجه) | **CC-BY-NC-SA-4.0** — النص في `eval/arudbench_ood/LICENSE` |
| المُرمِّز: `tokenizer/` | **CC-BY-NC-SA-4.0** |
| التوثيق: هذا الملف و`TRAINING_RECIPE.md` وباقي ملفات الشرح | **CC-BY-NC-SA-4.0** |
| أوزان النموذج على Hugging Face (مجلدات `base/` و`poetry/` و`chat/` وبطاقة النموذج) | **CC-BY-NC-SA-4.0** |
| البيانات الخام الخارجية غير المرفقة | غير مغطاة بأي من الرخصتين — راجع شروط كل مصدر في جدول المصادر أعلاه وملف `NOTICE` |

## الاستشهاد

```bibtex
@misc{arabic_poetry_v25,
  title        = {Sa'luk v2.5: A 127M From-Scratch Arabic Poetry LM with a Hybrid Prosodic Tokenizer and Independent Arud Verifier},
  author       = {alucardx2010},
  year         = {2026},
  howpublished = {GitHub: \url{https://github.com/Abdulrahman-khyry/saaluk}},
  note         = {Weights: \url{https://huggingface.co/alucardx2010/saaluk}}
}
```

## شكر وتاريخ المشروع

- v2 (الأساس): ~2.017 مليار توكن، مُرمِّز 32k؛ شمل التيار الأساسي 26.8 مليون توكن TinyStories عربية مترجمة آليًا (1.47%)، وصفرًا منها في الـcooldown والمراحل اللاحقة.
- v2.5: توسيع المفردات إلى 36,864 + 500M توكن تدريب مستمر + 67.8M توكن mid-training + SFT (16,449 تدريب / 332 تحقق، دورتان) + Chat SFT v2.
- تفاصيل المصادر والنتائج الكاملة في [`TRAINING_RECIPE.md`](TRAINING_RECIPE.md) و`eval/results/` وبطاقة النموذج على Hugging Face.
