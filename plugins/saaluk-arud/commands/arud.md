---
description: Audit and scan an Arabic verse or poem for Al-Khalil v3 prosody, Qafiya anatomy, Nahw, Sarf, and diacritics in one call
---

افحص وقطّع النص الشعري التالي عروضياً ونحوياً وصرفياً بدقة الخليل v3:
$ARGUMENTS

### التعليمات:
1. إذا كان بيتاً واحداً استدعِ `verify_bayt(mode="classical", check_nahw=True)` مرة واحدة؛ وإذا كان بيتين فأكثر استدعِ `verify_poem(mode="classical", check_nahw=True)` مرة واحدة.
2. إذا طلب المستخدم إصلاح بيت مكسور، استدعِ `diagnose_and_guide_repair` ثم أرسل 6 بدائل شعرية قوية للشطر المكسور عبر `evaluate_candidates` في استدعاء واحد (مع الحفاظ على الشطر السليم حرفياً).
3. اعرض النتيجة بوضوح: البحر والدائرة الخليلية، التفاعيل والزحافات، الكتابة العروضية، تشريح القافية (الروي، المجرى، الردف، التأسيس)، وتقرير النحو والصرف والتشكيل دون إطالة.
