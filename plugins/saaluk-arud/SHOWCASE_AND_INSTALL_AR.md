# حزمة صعلوك: محرك الخليل v3 + مدقق النحو والصرف (MCP Server + AI Plugin + Skill)

هذه الحزمة المستقلة بالكامل (**بدون أي مكتبات خارجية، بدون `torch`، بدون GPU — فقط Python 3.10+**) تحوّل أي نموذج ذكاء اصطناعي (**OpenCode / Claude Desktop / Claude Code / Cursor / Antigravity / Gemini CLI / VS Code / Fanar Agents**) إلى شاعر ومدقّق عروضي ونحوي وصرفي بدقة حتمية **100%**.

---

## ماذا تحتوي هذه الحزمة؟

* `server/saaluk_arud_mcp.py` + `verifier.py` + `fluency.py`: **خادم MCP قياسي (JSON-RPC 2.0 over stdio)** بدون أي اعتماديات خارجية، يوفّر **7 أدوات + برومبتين + مرجعين**:
  1. **`evaluate_candidates` (الأداة الأساسية — البطولة الدفعية وحصد القصيدة الكاملة):** يولّد الـ AI من 4 إلى 6 مرشحات (لبيت واحد) أو 12–24 بيتاً متنوعاً (`target_count: N` لقصيدة كاملة) في استدعاء واحد؛ فتعاقب الأداة المكسور والخطأ النحوي/الصرفي والإفراط في الإضمار/العصب والحشو الآلي الركيك (`في كل حين`/`مدى الدهر`) وتمنع الإيطاء ونسخ القوالب وسناد التوجيه، وتحصد القصيدة الفائزة خلال `< 15 ms` أو تعيد الصدور السليمة (`best_valid_sadrs`) وأقرب الإخفاقات (`closest_failures`) بخريطة مقاطع كلمة-بكلمة (`sadr_words`/`ajuz_words`).
  2. `verify_bayt`: فحص بيت واحد (16 بحراً خليلياً، الدوائر الخمس، الأعاريض والأضرب الصارمة، التصريع، الزحافات والعلل بوضعين `classical` و`strict`، الكتابة العروضية، رموز الخليل، القافية 8 حقول + فحص النحو والصرف والتشكيل).
  3. `verify_poem`: فحص قصيدة كاملة عبر **11 بوابة حتمية** (وحدة البحر والوزن، توحيد الضرب، وحدة الروي، منع الإقواء، سناد الردف، سناد التأسيس، الإيطاء بتطبيع سوابق الأفعال المضارعة والأجوف والمضعّف واللواصق وضمائر الوصل، ثبات هاء الوصل، السلامة النحوية والصرفية، **منع نسخ القوالب (`no_template_cloning`)**، و**منع سناد التوجيه (`no_sinad_tawjih`)**).
  4. `scan_hemistich`: تقطيع شطر واحد سريعاً.
  5. `diagnose_and_guide_repair`: تشخيص جراحي مضغوط للبيت المكسور مع خريطة مقاطع كلمة-بكلمة وفرق المقاطع (`syllable_delta`) وتنبيهات الركاكة.
  6. `audit_nahw_and_sarf`: مدقق النحو والصرف والتشكيل (0% إنذار كاذب عبر 128 بيتاً تراثياً).
  7. `list_meters_and_rules`: مرجع أوزان وأعاريض وأضرب البحور الـ 16.
* `commands/poem.md` + `commands/arud.md`: **أوامر سلاش جاهزة لـ OpenCode** (`/poem` للتأليف الدفعي الفوري، و`/arud` للفحص الفوري).
* `plugin.json` + `mcp_config.json` + `skills/arabic-prosody-arud/SKILL.md` + `rules/AGENTS.md`: **بلاجن وسكيل وقواعد جاهزة** لـ OpenCode وAntigravity وClaude Code.
* `configs/`: ملفات إعداد جاهزة للنسخ لـ **OpenCode (`opencode.json`), Claude Desktop, Cursor, Gemini CLI, VS Code**.

---

## التركيب السريع (أقل من دقيقة)

### 1. في OpenCode (مع أوامر `/poem` و`/arud`)
* انسخ المجلد إلى `%USERPROFILE%\.config\opencode\saaluk-arud\`
* انسخ `commands\poem.md` و`commands\arud.md` إلى `%USERPROFILE%\.config\opencode\commands\`
* انسخ `configs\opencode.json` إلى `%USERPROFILE%\.config\opencode\opencode.json` وعدّل المسار.
* اكتب مباشرة في OpenCode: `/poem قصيدة من 4 أبيات عن الشجاعة بأسلوب عنترة على بحر الكامل وروي الميم`

### 2. في Antigravity
الحزمة مثبّتة جاهزة بالفعل في:
`%USERPROFILE%\.gemini\config\plugins\saaluk-arud\`
(أو على أي جهاز آخر: انسخ مجلد `saaluk-arud-mcp-plugin` داخل `~/.gemini/config/plugins/saaluk-arud/` وعدّل مسار `saaluk_arud_mcp.py` في `mcp_config.json`).

### 3. في Claude Desktop / Cursor / Gemini CLI / VS Code
انسخ الإعداد التالي (واستبدل المسار بمكان الملف على جهازك):

```json
{
  "mcpServers": {
    "saaluk-arud-mcp": {
      "command": "python",
      "args": ["/ABSOLUTE/PATH/TO/saaluk-arud-mcp-plugin/server/saaluk_arud_mcp.py"],
      "env": {
        "PYTHONUTF8": "1"
      }
    }
  }
}
```

### 4. أو من مستودع GitHub مباشرة (`saaluk`)
```bash
git clone https://github.com/Abdulrahman-khyry/saaluk.git
python -m arabic_poetry.mcp_server
```

---

## تجربة حيّة (Live Showcase عبر `saaluk_arud_mcp.py` — 11/11 بوابة 100%)

طلب م. حمدي مبارك: **«اكتب قصيدة عن الشجاعة بأسلوب عنترة بن شداد»** (بحر الكامل التام الصحيح، روي الميم المكسورة، مع توحيد ألف التأسيس):

> يَا سَائِلِي عَنْ هِمَّتِي وَصَوَارِمِي &nbsp;&nbsp; إِنِّي أَخُو الْهَيْجَاءِ يَوْمَ تَزَاحُمِ
> أَلْقَى الْخُطُوبَ بِثَابِتٍ لَا يَنْثَنِي &nbsp;&nbsp; وَأَرُدُّ عَادِيَةَ الرِّمَاحِ بِصَارِمِ
> إِنْ قِيلَ مَنْ لِلْخَطْبِ قُمْتُ مُبَادِرًا &nbsp;&nbsp; لَا أَرْهَبُ الْأَعْدَاءَ بَيْنَ ضَيَاغِمِ
> فَالْمَجْدُ لَا يُعْطَى لِغَيْرِ مُغَامِرٍ &nbsp;&nbsp; يَسْمُو بِعَزْمٍ صَادِقٍ وَمَكَارِمِ

**نتيجة التحقق الآلي عبر MCP (`verify_poem`, `mode="strict"`, `check_nahw=True`):**
* **البحر:** الكامل (تام — دائرة المؤتلف) · **الضرب:** `مُتَفَاعِلُنْ` (صحيح موحّد)
* **القافية:** روي الميم · مجرى الكسرة · مطلقة · المتدارك · تأسيس موحّد في الأبيات الأربعة (`تَزَاحُمِ / بِصَارِمِ / ضَيَاغِمِ / مَكَارِمِ`)
* **البوابات:** **11/11 PASS (100%)** — وحدة البحر، توحيد الضرب، وحدة الروي، السلامة من الإقواء، سناد الردف، سناد التأسيس، الإيطاء، ثبات هاء الوصل، السلامة النحوية والصرفية والتشكيلية، منع نسخ القوالب، ومنع سناد التوجيه.

---

## المزامنة التلقائية والتحقق (Single Source of Truth)
```bash
python scripts/sync_plugin.py --check       # فحص التطابق وتجميع جميع ملفات Python (يُستخدم في CI)
python scripts/sync_plugin.py --sync-local  # مزامنة النسخ المحلية (Antigravity / OpenCode / Desktop ZIP)
```
