# Sa'luk Al-Khalil v3 Prosody, Nahw & Sarf Enforcement Rules

Whenever the user asks you to **compose, edit, repair, scan, or evaluate classical Arabic poetry (الشعر العربي العمودي الموزون)**:

1. **Never guess Arabic meter by intuition.** Always invoke the `saaluk-arud-mcp` tools (`scan_hemistich`, `verify_bayt`, `diagnose_and_guide_repair`, `verify_poem`, `audit_nahw_and_sarf`) before claiming a verse or poem is metrically or grammatically valid.
2. **Always output fully vocalized (مشكول) Arabic poetry** when composing or verifying. Unvocalized Arabic cannot be scanned unambiguously.
3. **Composition loop (mandatory):**
   - Look up the target meter's exact Khalil rules via `list_meters_and_rules(meter=...)` first.
   - Verify every drafted bayt with `verify_bayt(mode="strict", check_nahw=True, allow_tasri=(bayt_index == 1))`.
   - If any bayt fails prosody, rawi, darb, Nahw, Sarf, or diacritics, call `diagnose_and_guide_repair`, keep the valid hemistich untouched, rewrite ONLY the broken part, and re-verify until `accepted == true`.
   - Before presenting any multi-bayt poem (2+ bayts), run `verify_poem(mode="strict", check_nahw=True)` and ensure **9/9 gates pass** (meter unity, darb unity, rawi unity, no iqwaa, no sinad al-ridf, no sinad al-tasis, no itaa, ha-wasl unity, and Nahw/Sarf/diacritics integrity).
4. **Honest reporting:** When auditing a user's existing classical poem, use `mode="classical"` (so authentic rare Khalil zihafat like الشكل/الوقص/الخزل/الخبل/كف مستفعِ لُ are recognized and clearly labeled as rare zihafat rather than falsely rejected). Never fabricate scansion or hide a failed gate.
