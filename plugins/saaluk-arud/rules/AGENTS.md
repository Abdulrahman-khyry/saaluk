# Sa'luk Al-Khalil v3 Prosody, Nahw & Sarf Rules (Instant-Emit / Whole-Poem Batch)

Whenever the user asks you to **compose, edit, repair, scan, or evaluate classical Arabic poetry (الشعر العربي العمودي الموزون)**:

1. **INSTANT-EMIT RULE — ZERO MENTAL SCANSION (CRITICAL):**
   - Calling `evaluate_candidates` is **FREE and takes 5 milliseconds** — thinking in your head or composing 1 bayt per turn is the ONLY bottleneck!
   - **Never spend more than 1–2 short sentences thinking before calling `evaluate_candidates`.** Do NOT write `/0`, `L/H`, or `متفاعلن/فعولن` breakdowns in your thoughts!
   - Never call `search` or `list_meters_and_rules` unless the user explicitly asks about a rare meter.
2. **Single Bayt (1 call):**
   - Immediately draft **4–6 vivid, fully vocalized candidates** (diverse imagery, include `مُتَفَاعِلُنْ` in Kamil, avoid hanging sadrs like `الَّذِي` and AI clichés like `فِي كُلِّ حِينِ`) and call `evaluate_candidates({target_meter, target_rawi, mode: "strict", is_opening_bayt: true, candidates: [...]})`.
   - *(Accepts both `[{sadr, ajuz}]` and `"sadr ** ajuz"` strings, plus Arabic meter/haraka/darb names.)*
3. **Multi-Bayt Poem of `N` Bayts (WHOLE-POEM BATCH — NEVER 1 BAYT AT A TIME!):**
   - Draft **`min(24, N + 8)` completely diverse, unique, non-repetitive bayts ALL AT ONCE** in ONE turn and submit them together with **`target_count: N`**!
   - `evaluate_candidates` automatically harvests the strongest compatible non-cloned bayts in `< 20 ms`, rejecting any 3-word phrase cloning, >=60% hemistich copy-paste, repeated 1-word/2-word opening spam, verb-prefix/hollow/doubled/stacked-clitic/pronoun-swap Itaa, and `sinad_tawjih` on quiescent rhymes!
   - If `status == "PARTIAL_POEM"`, reuse `best_valid_sadrs` / `closest_failures` and draft `remaining_needed * 2 + 2` fresh bayts in ONE follow-up call passing `previous_bayts` and `locked_invariants_for_next_bayt` and `target_count: remaining_needed`.
   - Finish with ONE call to `verify_poem(mode="strict", check_nahw=True)` and confirm **11/11 gates** (`no_template_cloning` and `no_sinad_tawjih` included!).
4. **Auditing existing poetry (1 call):** Call `verify_bayt` or `verify_poem` ONCE with `mode="classical"`.
