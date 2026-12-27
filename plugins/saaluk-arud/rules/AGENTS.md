# Sa'luk Al-Khalil v3 Prosody, Nahw & Sarf Rules (Instant-Emit / Zero-Overthinking)

Whenever the user asks you to **compose, edit, repair, scan, or evaluate classical Arabic poetry (الشعر العربي العمودي الموزون)**:

1. **INSTANT-EMIT RULE — DO NOT THINK LONG BEFORE CALLING THE TOOL (CRITICAL):**
   - Calling `evaluate_candidates` is **FREE and takes 5 milliseconds** — thinking in your head for 60 seconds trying to count syllables is the ONLY bottleneck!
   - **Never spend more than 1–2 short sentences thinking before calling `evaluate_candidates`.** Do NOT write `/0`, `L/H`, or `متفاعلن/فعولن` breakdowns in your thoughts!
   - Never call `search` or `list_meters_and_rules` unless the user specifically asks about a rare meter.
2. **Exact Tool Call Shape (Copy Directly — Zero Schema Guessing):**
   ```json
   evaluate_candidates({
     "target_meter": "kamil",
     "target_rawi": "م",
     "mode": "strict",
     "is_opening_bayt": true,
     "candidates": [
       {"sadr": "...", "ajuz": "..."},
       {"sadr": "...", "ajuz": "..."}
     ]
   })
   ```
   *(Also accepts `"sadr ** ajuz"` strings and Arabic meter/haraka/darb names!)*
3. **Fast Batch Workflow:**
   - Immediately draft **4–6 vivid, fully vocalized candidates** by poetic ear (avoid hanging sadrs like `الَّذِي` and avoid AI cliché fillers like `فِي كُلِّ حِينِ`/`مَدَى الدَّهْرِ`, and include `مُتَفَاعِلُنْ` in Kamil) and call `evaluate_candidates` right away.
   - If `status == "ACCEPTED"`: accept `winner` immediately! For a single bayt, present it right away; for multi-bayt poems, pass `locked_invariants_for_next_bayt` to the next bayt and run `verify_poem` ONCE at the end.
   - If `status == "RETRY_BATCH"` and `best_valid_sadrs` is non-empty: lock the best sadr in `locked_sadr` and immediately send **4–6 fresh `ajuz` strings** in ONE call (again, no long mental scansion!). Stop as soon as you have a winner (normally 1–2 calls, max 5).
4. **Auditing existing poetry (1 call):** Call `verify_bayt` or `verify_poem` ONCE with `mode="classical"`.
