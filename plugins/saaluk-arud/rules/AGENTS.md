# Sa'luk Al-Khalil v3 Prosody, Nahw & Sarf Enforcement Rules (Anti-Loop)

Whenever the user asks you to **compose, edit, repair, scan, or evaluate classical Arabic poetry (الشعر العربي العمودي الموزون)**:

1. **Never guess Arabic meter by intuition, and NEVER enter a 1-by-1 trial-and-error loop.**
   - Do **NOT** call `scan_hemistich` or `verify_bayt` repeatedly on single drafts while composing.
   - Do **NOT** talk to yourself or try to count syllables manually in prose between tool calls.
2. **Always output fully vocalized (مشكول) Arabic poetry** with strong, vivid classical diction. Avoid weak AI cliché padding (`فِي كُلِّ حِينِ`, `مَدَى الدَّهْرِ`, `بِكُلِّ مَكَانِ`, `بِغَيْرِ تَرَدُّدِ`, `لَا يَنْقَضِي`).
3. **Batch Generate-and-Punish Composition Loop (HARD CAP: 3 rounds per bayt):**
   - For each bayt, draft **6 to 8 strong, eloquent, fully vocalized candidates in ONE turn** and send ALL of them in ONE call to `evaluate_candidates(target_meter=..., target_rawi=..., candidates=[...], mode="strict", is_opening_bayt=(bayt_index == 1), ...)`.
   - `evaluate_candidates` deterministically punishes broken meter/Qafiya/Nahw/Sarf AND cliché rakaka, and picks the strongest `winner`.
   - If `status == "ACCEPTED"`, lock the `winner` immediately and pass its `locked_invariants_for_next_bayt` (`required_darb_class`, `required_rawi_haraka`, `required_ridf`, `required_tasis`, `used_rhyme_words`) to the next bayt.
   - If `status == "RETRY_BATCH"` and `best_valid_sadrs` is non-empty, lock the strongest poetic sadr in `locked_sadr` and send **6 fresh eloquent `ajuz` candidates** in ONE call. Otherwise adjust using `sadr_delta`/`ajuz_delta` and `broken_word`.
   - **Hard stop:** Never exceed **3 `evaluate_candidates` calls on any single bayt**.
   - Before presenting a multi-bayt poem (2+ bayts), run **1 single final call** to `verify_poem(mode="strict", check_nahw=True)` and ensure **9/9 gates pass**.
4. **Honest auditing:** When auditing a user's existing verse/poem, call `verify_bayt` or `verify_poem` ONCE with `mode="classical"` so authentic rare Khalil zihafat are accurately labeled. Never fabricate scansion or hide a failed gate.
