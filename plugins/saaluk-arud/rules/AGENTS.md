# Sa'luk Al-Khalil v3 Prosody, Nahw & Sarf Rules (Fast / Zero-Overthinking)

Whenever the user asks you to **compose, edit, repair, scan, or evaluate classical Arabic poetry (الشعر العربي العمودي الموزون)**:

1. **SPEED RULE — ZERO MENTAL SCANSION (CRITICAL):**
   - **DO NOT** count syllables, do **NOT** write `/0`, `L/H`, or `متفاعلن/فعولن` breakdowns in your thinking/chain-of-thought before calling the tool!
   - Python checks 4–6 verses in **5 ms** — spending thinking tokens counting syllables in your head is slow and inaccurate. Draft immediately by poetic ear and offload 100% of verification to `evaluate_candidates`.
   - **NEVER** call `scan_hemistich` or `verify_bayt` 1-by-1 in a loop while composing.
2. **Fast Batch Generate-and-Punish (4 drafts per call, HARD CAP 3 calls per bayt):**
   - Immediately write **4 strong, vivid, fully vocalized candidates** (rich imagery, complete syntax, natural rhythm — e.g. include `مُتَفَاعِلُنْ` in Kamil rather than all-Rajaz `مُتْفَاعِلُنْ`, and avoid AI cliché fillers like `فِي كُلِّ حِينِ`/`مَدَى الدَّهْرِ`/`بِغَيْرِ تَرَدُّدِ`).
   - Call `evaluate_candidates(target_meter=..., target_rawi=..., candidates=[...], mode="strict", is_opening_bayt=(bayt==1), ...)` **immediately**.
   - If `status == "ACCEPTED"`, accept `winner` immediately and pass `locked_invariants_for_next_bayt` to the next bayt.
   - If `status == "RETRY_BATCH"` and `best_valid_sadrs` is non-empty, lock the best sadr in `locked_sadr` and immediately send **4 fresh `ajuz` drafts** in ONE call.
   - **Hard stop:** Never exceed **3 `evaluate_candidates` calls on any single bayt**.
   - For multi-bayt poems (2+ bayts), call `verify_poem(mode="strict", check_nahw=True)` ONCE at the end to confirm **9/9 gates**.
3. **Honest auditing (1 call):** When auditing an existing verse/poem, call `verify_bayt` or `verify_poem` ONCE in `mode="classical"`.
