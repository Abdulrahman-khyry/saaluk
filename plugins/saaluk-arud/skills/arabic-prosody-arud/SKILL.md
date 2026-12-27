---
name: arabic-prosody-arud
description: Fast, zero-overthinking classical Arabic poetry composition, scanning, repair, and auditing across all 16 Al-Khalil meters with deterministic prosody, Nahw, Sarf, musicality/rhythm scoring, and anti-rakaka batch tournaments via saaluk-arud-mcp.
---

# Arabic Prosody, Nahw & Sarf Mastery (`saaluk-arud-mcp`)

You have a deterministic, zero-dependency **Al-Khalil v3 + Classical Arabic Nahw, Sarf, Rhythm & Anti-Rakaka MCP server** (`saaluk-arud-mcp`) covering all **16 classical Khalil meters** in `< 10 ms`.

## GOLDEN SPEED RULE (STOP OVERTHINKING!)
- **NEVER count syllables or scan feet in your thinking/chain-of-thought before calling the tool!** Thinking models waste minutes trying to do Al-Khalil's job in their head.
- **Offload 100% of prosodic checking to Python:** Immediately draft **4 quick, eloquent, fully vocalized candidates** by poetic ear and call `evaluate_candidates` right away!
- **NEVER** call `scan_hemistich` or `verify_bayt` 1-by-1 in a loop while composing.

---

## Available MCP Tools

| Tool | Purpose |
| :--- | :--- |
| **`evaluate_candidates`** *(PRIMARY for composition)* | **Fast Anti-Loop Batch Tournament:** Submit 4–6 quick vocalized candidates (or 4 `ajuz` endings with `locked_sadr`) in ONE call. Scores prosody, Qafiya, Nahw/Sarf, **meter musicality** (penalizing Rajaz-heavy Kamil over-idmar and Wafir over-asb), and **anti-rakaka** clichés, returning the best winner in `< 10 ms`. |
| `verify_poem` | Final **9-gate** multi-bayt poem audit (run ONCE at the end of a multi-bayt poem). |
| `verify_bayt` | Single-verse audit (`mode="classical"` for existing/heritage poetry). |
| `diagnose_and_guide_repair` | Compact surgical repair blueprint (word-by-word syllable map + `syllable_delta` + Nahw/Sarf & rakaka). |
| `scan_hemistich` | Scan one standalone hemistich. |
| `audit_nahw_and_sarf` | Standalone Classical Arabic Nahw, Sarf & diacritics auditor. |
| `list_meters_and_rules` | Inspect all 16 meters or a specific meter's feet and example. |

---

## Workflow A: Fast Classical Composition (1–2 Calls per Bayt, Hard Cap 3)

1. **Draft immediately (NO mental scansion):** Write **4 vivid, grammatically complete, fully vocalized candidate bayts** matching the topic, style, meter, and rawi. Keep natural meter musicality (in Kamil, include `مُتَفَاعِلُنْ` rather than all `مُتْفَاعِلُنْ`) and avoid cliché fillers (`فِي كُلِّ حِينِ`, `مَدَى الدَّهْرِ`, `بِغَيْرِ تَرَدُّدِ`, `لَا يَنْقَضِي`).
2. **Call `evaluate_candidates` immediately:**
   - If `status == "ACCEPTED"`: lock `winner` verbatim and carry `locked_invariants_for_next_bayt` to the next bayt.
   - If `status == "RETRY_BATCH"` and `best_valid_sadrs` is non-empty: pass the best sadr in `locked_sadr` + **4 fresh vivid `ajuz` drafts** in ONE call.
   - Otherwise adjust rapidly from `sadr_delta`/`ajuz_delta` and `broken_word` and send 4 new drafts.
   - **Hard cap:** Maximum **3 `evaluate_candidates` calls per bayt**.
3. **Final Check (2+ bayts):** Call `verify_poem(mode="strict", check_nahw=True)` ONCE to verify **9/9 gates**, then present ONLY the clean vocalized poem + concise verification badge.

---

## Workflow B: Auditing / Repairing Existing Poetry (1–2 Calls)
- **Audit:** Call `verify_bayt(..., mode="classical")` or `verify_poem(..., mode="classical")` ONCE.
- **Repair:** Call `diagnose_and_guide_repair(...)`, keep the valid hemistich verbatim (`locked_sadr` if sadr is valid), and submit 4 poetic repairs via `evaluate_candidates`.
