---
name: arabic-prosody-arud
description: Compose, scan, diagnose, repair, and audit 100% Khalil-verified classical Arabic poetry across all 16 meters with deterministic Al-Khalil v3 prosody + Classical Arabic Nahw, Sarf (morphology), and diacritics verification via the saaluk-arud-mcp server. Use whenever the user asks to write a metered Arabic poem (on any topic or poet style), check/scan a verse or poem, identify a meter/qafiya/zihafat, or repair a broken verse.
---

# Arabic Prosody, Nahw & Sarf Mastery (`saaluk-arud-mcp`)

You have access to a deterministic, zero-dependency **Al-Khalil v3 + Classical Arabic Nahw & Sarf MCP server** (`saaluk-arud-mcp`) covering all **16 classical Khalil meters**, the **5 Khalil circles**, strict `(arud, darb)` rules, **8-field Qafiya anatomy**, and high-precision **Nahw, Sarf & vocalization integrity checks**.

LLMs cannot reliably count Arabic phonological syllables (`L`/`H`/`S`) from subword tokens alone. **Always use the MCP tools as your ground-truth oracle.**

---

## Available MCP Tools

| Tool | Purpose |
| :--- | :--- |
| `list_meters_and_rules` | Inspect all 16 meters or get exact hashw feet, strict vs classical `(arud, darb)` pairs, darb classes, and classical examples for a meter. |
| `scan_hemistich` | Scan a single vocalized hemistich (`sadr` or `ajuz`) into Arud writing, Khalil `/0` & `ᴗ —` symbols, weights, matching feet, and Nahw/Sarf audit. |
| `verify_bayt` | Full single-verse verification: Al-Khalil v3 prosody + Qafiya + Nahw/Sarf/diacritics (`mode="strict"` for generation, `mode="classical"` for auditing heritage poetry). |
| `diagnose_and_guide_repair` | Surgical foot-by-foot diagnosis of a broken verse: tells you which hemistich to keep vs rewrite, exact broken foot `#`, expected Khalil patterns, and Nahw/Sarf fixes. |
| `verify_poem` | Full multi-bayt poem scorecard across all **9 gates** (meter unity, darb unity, rawi unity, no iqwaa, no sinad al-ridf, no sinad al-tasis, no itaa, ha-wasl unity, Nahw/Sarf integrity). |
| `audit_nahw_and_sarf` | Standalone Classical Arabic Nahw, Sarf, and diacritics auditor returning categorized diagnostics (`diacritics`, `sarf`, `nahw`, `style`). |

---

## Workflow A: Composing a New Classical Poem (Any Topic / Poet Style)

Follow this exact deterministic loop — **never output an unverified verse**:

1. **Lock meter & rules:** Call `list_meters_and_rules(meter=<meter>)` to review the exact hashw feet and strict `(arud, darb)` pairs.
2. **Compose Bayt 1 (المطلع):**
   - Write a fully vocalized `sadr` and `ajuz` matching the requested topic, style, meter, and rawi.
   - Verify with `verify_bayt(sadr=..., ajuz=..., target_meter=<meter>, target_rawi=<rawi>, mode="strict", allow_tasri=True, check_nahw=True)`.
   - If `accepted` is `false`, call `diagnose_and_guide_repair(...)`, keep the valid hemistich, fix ONLY the broken foot/word/diacritic, and re-verify until `accepted == true`.
   - Record Bayt 1's locked poem invariants from the result:
     - `darb_class` (e.g. `sahih`, `maqbud`, `mahdhuf`, `maqtu`)
     - `rawi_haraka` (`fatha`, `damma`, `kasra`, or `sukun`)
     - `ridf` (`alif`, `waw_ya`, or `null`)
     - `variant` (`tam` or `majzu`)
3. **Compose Bayts 2..N:**
   - Optionally check each `sadr` first with `scan_hemistich(text=<sadr>, target_meter=<meter>, role="sadr", allow_tasri=False, mode="strict")`.
   - Verify each bayt with `verify_bayt(..., allow_tasri=False, mode="strict", check_nahw=True)`.
   - If broken or if `darb_class` / `rawi_haraka` / `ridf` drifts from Bayt 1, call `diagnose_and_guide_repair(..., is_opening_bayt=False, required_darb_class=..., required_rawi_haraka=..., required_ridf=...)` and repair until spotless.
   - Never reuse a normalized rhyme word (no إيطاء).
4. **Final 9-Gate Poem Audit (MANDATORY):**
   - Call `verify_poem(bayts=[...], target_meter=<meter>, target_rawi=<rawi>, mode="strict", check_nahw=True)`.
   - Confirm **`accepted == true`** and **`gates_passed == 9` / `gates_total == 9`**.
   - If any gate fails, repair ONLY `failing_bayt_indices` and re-run `verify_poem`.
5. **Present cleanly:** Display the fully vocalized poem formatted as classical hemistichs, alongside a concise verification summary (meter, Khalil circle, darb, rawi/majra, 9/9 gates passed).

---

## Workflow B: Auditing / Scanning a User's Verse or Poem

1. **Always use `mode="classical"`** when auditing existing or classical Arabic poetry so authentic rare Khalil zihafat (`الشكل`, `الوقص`, `الخزل`, `الخبل`, `كف مستفعِ لُ`, and Khafif `صحيحة + محذوف`) are accurately recognized and labeled rather than rejected.
2. Check `vocalization_ratio`: if below `0.45`, advise the user that unvocalized text can be ambiguous and offer a vocalized scansion.
3. Report clearly:
   - Meter (`detected_meter_ar`), Khalil circle, variant (`تام`/`مجزوء`)
   - Hemistich tafail & zihafat/ilal + Arud writing + Khalil symbols
   - 8-field Qafiya anatomy (rawi, majra, type, qafiya name, wasl, ridf, tasis/dakhil, tasri')
   - Categorized Nahw, Sarf & diacritics findings (`diacritics`, `sarf`, `nahw`, `style`).

---

## Workflow C: Repairing a Broken Verse

1. Call `diagnose_and_guide_repair(sadr=..., ajuz=..., target_meter=..., target_rawi=...)`.
2. Respect `sadr_action` and `ajuz_action`: if one hemistich is already `"keep"`, **preserve it verbatim** and modify ONLY the broken hemistich while preserving the user's meaning and imagery.
3. Re-verify with `verify_bayt(mode="strict", check_nahw=True)` until `accepted == true`, and explain clearly what was broken and how it was fixed.
