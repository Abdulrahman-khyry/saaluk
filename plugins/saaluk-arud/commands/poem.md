---
description: Instant, eloquent, 100% Al-Khalil + Nahw/Sarf verified classical Arabic poetry (whole-poem batch harvesting, zero template cloning, zero slow loops)
---

اكتب الشعر المطلوب فوراً بناءً على طلب المستخدم:
$ARGUMENTS

### قاعدة السرعة القصوى (اقرأها ونفّذها حرفياً):
- **استدعاء `evaluate_candidates` مجاني وفوري (5 مللي ثانية) — التفكير الطويل أو التأليف بيتاً ببيت هو العدو الوحيد!**
- **ممنوع تفكر أكتر من جملتين قبل استدعاء الأداة، وممنوع تحسب مقاطع `/0` أو `L/H` في تفكيرك الداخلي!**
- **ممنوع تكرار القوالب بين الأبيات** (مثل تكرار `إِنِّي أَنَا...` أو `بَلْ أَلْتَقِي...` أو `أَحْمِي حِمَى...`) — الأداة ترفض تلقائياً أي نسخ قالب أو تكرار 3 كلمات متتالية بين الأبيات!

### خطوات التنفيذ السريعة:
1. **لبيت واحد:** أرسل فوراً **4–6 أبيات جزلة ومشكولة بالكامل** في استدعاء واحد إلى `tools["saaluk-arud-mcp"].evaluate_candidates({target_meter, target_rawi, mode: "strict", is_opening_bayt: true, candidates: [...]})`.
2. **لقصيدة كاملة من `N` أبيات (مثل 4 أو 10 أبيات) — ممنوع التأليف بيتاً ببيت!**
   - اكتب **دفعة واحدة كبيرة ومتنوعة من `min(24, N + 8)` بيتاً مختلف الصور والتراكيب والقوافي** في رسالة واحدة، وأرسلها كلها دفعة واحدة في استدعاء **واحد** مع **`target_count: N`**:
     ```json
     {
       "target_meter": "kamil",
       "target_rawi": "م",
       "target_count": 10,
       "mode": "strict",
       "is_opening_bayt": false,
       "candidates": ["صدر 1 ** عجز 1", "صدر 2 ** عجز 2", "..."]
     }
     ```
   - الأداة ستحصد فوراً كل الأبيات السليمة المتوافقة عروضياً ونحوياً وبلا إيطاء وبلا نسخ قوالب في `selected_poem`!
   - إذا أرجعت `status == "PARTIAL_POEM"` وبقي `remaining_needed` بيتاً، أرسل فوراً دفعة واحدة سريعة من `remaining_needed * 2 + 2` أبيات جديدة مع تمرير `previous_bayts: selected_poem` و`locked_invariants_for_next_bayt` و`target_count: remaining_needed`.
3. **التوثيق النهائي (للقصيدة من بيتين فأكثر):** استدعِ `verify_poem({bayts: [...], target_meter, target_rawi, mode: "strict", check_nahw: true})` مرة واحدة لتأكيد **10/10 بوابات** (بما فيها منع نسخ القوالب)، ثم اعرض القصيدة المشكولة + سطر التوثيق المختصر فقط.
