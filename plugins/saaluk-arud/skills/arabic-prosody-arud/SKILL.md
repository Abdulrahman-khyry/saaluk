---
name: arabic-prosody-arud
description: Compose, scan, diagnose, repair, and audit 100% Khalil-verified classical Arabic poetry across all 16 meters with deterministic Al-Khalil v3 prosody + Classical Arabic Nahw, Sarf (morphology), anti-rakaka scoring, and batch tournament verification via the saaluk-arud-mcp server. Use whenever the user asks to write a metered Arabic poem (on any topic or poet style), check/scan a verse or poem, identify a meter/qafiya/zihafat, or repair a broken verse.
---

# Arabic Prosody, Nahw & Sarf Mastery (`saaluk-arud-mcp`)

You have access to a deterministic, zero-dependency **Al-Khalil v3 + Classical Arabic Nahw, Sarf & Anti-Rakaka MCP server** (`saaluk-arud-mcp`) covering all **16 classical Khalil meters**, the **5 Khalil circles**, strict `(arud, darb)` rules, **8-field Qafiya anatomy**, and **batch generate-and-punish candidate tournaments**.

LLMs cannot reliably count Arabic phonological syllables (`L`/`H`/`S`) from subword tokens alone — AND testing 1 verse at a time causes slow loops and weak filler poetry. **Always compose via batch tournaments (`evaluate_candidates`) so you get strong, vivid poetry in 1–2 tool calls per bayt.**

---

## Available MCP Tools

| Tool | Purpose |
| :--- | :--- |
| **`evaluate_candidates`** *(PRIMARY for composition)* | **Anti-Loop Batch Tournament:** Submit 6–8 eloquent vocalized candidates (or 6–8 `ajuz` endings with `locked_sadr`) in ONE call. Deterministically punishes meter/Qafiya/Nahw/Sarf errors AND robotic AI cliché filler (ركاكة), harvests valid sadrs, gives per-word syllable maps (`sadr_words`/`ajuz_words`), and picks the strongest `winner`. |
| `verify_poem` | Final **9-gate** multi-bayt poem audit (meter unity, darb unity, rawi unity, no iqwaa, no sinad al-ridf, no sinad al-tasis, no itaa, ha-wasl unity, Nahw/Sarf integrity). |
| `verify_bayt` | Single-verse verification (`mode="classical"` for auditing heritage poetry, `mode="strict"` for strict checks). |
| `diagnose_and_guide_repair` | Compact surgical repair blueprint for an existing broken verse (word-by-word syllable map, `syllable_delta`, `sadr_action`/`ajuz_action`, Nahw/Sarf & rakaka warnings). |
| `scan_hemistich` | Scan a single vocalized hemistich into Arud writing, Khalil symbols, weights, and Nahw/Sarf audit. |
| `audit_nahw_and_sarf` | Standalone Classical Arabic Nahw, Sarf, and diacritics auditor (`diacritics`, `sarf`, `nahw`, `style`). |
| `list_meters_and_rules` | Inspect all 16 meters or get exact feet, strict vs classical `(arud, darb)` pairs, and classical examples. |

---

## Workflow A: Composing a Classical Poem (Zero-Loop Batch Tournament)

**HARD RULES:**
- **NEVER** call `scan_hemistich` or `verify_bayt` 1-by-1 in a loop while composing.
- **NEVER** monologue about counting syllables between tool calls — draft rich poetic candidates and let `evaluate_candidates` judge them in < 10 ms.
- **NEVER** sacrifice imagery for robotic filler (`فِي كُلِّ حِينِ`, `مَدَى الدَّهْرِ`, `بِغَيْرِ تَرَدُّدِ`, `بِكُلِّ مَكَانِ`, `لَا يَنْقَضِي`) — `evaluate_candidates` penalizes clichés (`-20` each).
- **HARD CAP:** Maximum **3 `evaluate_candidates` calls per bayt**.

### Step-by-Step Procedure:

1. **(Optional, 1 call max):** If you are unsure of the target meter's cadence, call `list_meters_and_rules(meter=<meter>)` ONCE to read its classical example and feet.
2. **Bayt 1 (المطلع — 1 to 2 calls):**
   - Write **6 to 8 strong, vivid, fully vocalized candidate bayts** matching the requested topic, poet style, meter, and rawi.
   - Submit ALL of them in ONE call:
     ```json
     evaluate_candidates({
       "target_meter": "<meter>",
       "target_rawi": "<rawi>",
       "is_opening_bayt": true,
       "mode": "strict",
       "candidates": [
         {"sadr": "...", "ajuz": "..."},
         ...
       ]
     })
     ```
   - If `status == "ACCEPTED"`: adopt `winner` verbatim and save `locked_invariants_for_next_bayt` (`required_darb_class`, `required_rawi_haraka`, `required_ridf`, `required_tasis`, `used_rhyme_words`).
   - If `status == "RETRY_BATCH"`:
     - If `best_valid_sadrs` is non-empty, lock the strongest poetic sadr into `locked_sadr` and send **6 fresh vivid `ajuz` candidates** in ONE call!
     - Otherwise inspect `sadr_delta` / `ajuz_delta` (`+N` too long / `-N` too short) and `broken_word` in `closest_failures`, and send 6 fresh full bayts.
3. **Bayts 2..N (1 to 2 calls per bayt, max 3):**
   - Pass Bayt 1's `locked_invariants_for_next_bayt` + `used_rhyme_words` + `is_opening_bayt: false` into `evaluate_candidates` with 6–8 vivid candidate bayts that advance the poem's meaning and imagery coherently.
4. **Final 9-Gate Verification (1 call):**
   - Call `verify_poem(bayts=[...], target_meter=<meter>, target_rawi=<rawi>, mode="strict", check_nahw=True)`.
   - Confirm **`accepted == true`** and **`9/9` gates passed**.
5. **Present cleanly:** Output ONLY the fully vocalized poem formatted as classical hemistichs + a concise verification summary (meter, Khalil circle, darb, rawi/majra, 9/9 gates). Do not dump internal drafts or monologue.

---

## Workflow B: Auditing / Scanning a User's Verse or Poem (1 Call)

1. Call `verify_bayt(..., mode="classical")` (for 1 bayt) or `verify_poem(..., mode="classical")` (for 2+ bayts) ONCE.
2. Report meter, Khalil circle, variant, tafail/zihafat, Arud writing, 8-field Qafiya anatomy, and Nahw/Sarf findings concisely.

---

## Workflow C: Repairing a User's Broken Verse (1–2 Calls)

1. Call `diagnose_and_guide_repair(sadr=..., ajuz=..., target_meter=..., target_rawi=...)`.
2. Inspect `sadr_action` / `ajuz_action`, `syllable_delta`, and `sadr_words` / `ajuz_words`.
3. Keep the valid hemistich verbatim (via `locked_sadr` if sadr is valid) and send 6 poetic repairs for the broken hemistich in ONE `evaluate_candidates` call until `status == "ACCEPTED"`.
