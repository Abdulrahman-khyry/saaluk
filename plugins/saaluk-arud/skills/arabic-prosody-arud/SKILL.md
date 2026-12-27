---
name: arabic-prosody-arud
description: Fast, zero-overthinking classical Arabic poetry composition (single bayt or whole-poem batch harvesting), scanning, repair, and 11-gate auditing across all 16 Al-Khalil meters with deterministic prosody, Nahw, Sarf, musicality scoring, anti-rakaka, anti-sinad-tawjih, and anti-template-cloning via saaluk-arud-mcp.
---

# Arabic Prosody, Nahw & Sarf Mastery (`saaluk-arud-mcp`)

You have a deterministic, zero-dependency **Al-Khalil v3 + Classical Arabic Nahw, Sarf, Rhythm, Anti-Rakaka & Anti-Cloning MCP server** (`saaluk-arud-mcp`) covering all **16 classical Khalil meters** in `< 10 ms`.

## GOLDEN SPEED RULES
1. **ZERO MENTAL SCANSION:** Never count syllables or write `/0`/`L/H` in your thoughts before calling `evaluate_candidates`. Offload 100% of counting to Python!
2. **NEVER COMPOSE MULTI-BAYT POEMS 1 BAYT PER TURN:** Use **`target_count: N`** and submit `min(24, N + 8)` diverse bayts in ONE call — finishes a 10-bayt poem in **2–3 calls (~25 seconds)** instead of 19 calls (5 minutes)!
3. **ZERO TEMPLATE CLONING & ZERO SINAD AL-TAWJIH:** Never clone a 3-word phrase, hemistich structure, repeated opening spam, or verb-prefix/pronoun-swap Itaa across bayts — both `evaluate_candidates` and `verify_poem` (Gate #10 `no_template_cloning` + Gate #11 `no_sinad_tawjih`) automatically reject them!

---

## Available MCP Tools

| Tool | Purpose |
| :--- | :--- |
| **`evaluate_candidates`** *(PRIMARY)* | **Whole-Poem & Single-Bayt Batch Tournament:** Submit 4–6 drafts (`target_count=1`) or 12–24 diverse drafts (`target_count=N`) in ONE call. Scores prosody, Qafiya, Nahw/Sarf, meter musicality (penalizing Rajaz-heavy Kamil / Wafir over-asb), anti-rakaka clichés, AND enforces zero itaa & zero template cloning (`previous_bayts`). |
| `verify_poem` | Final **11-gate** multi-bayt poem audit (meter unity, darb unity, rawi unity, no iqwaa, no sinad al-ridf, no sinad al-tasis, no itaa, ha-wasl unity, Nahw/Sarf integrity, **no template cloning**, and **no sinad al-tawjih**). |
| `verify_bayt` | Single-verse audit (`mode="classical"` for existing/heritage poetry). |
| `diagnose_and_guide_repair` | Compact surgical repair blueprint (word-by-word syllable map + `syllable_delta` + Nahw/Sarf & rakaka). |
| `scan_hemistich` | Scan one standalone hemistich. |
| `audit_nahw_and_sarf` | Standalone Classical Arabic Nahw, Sarf & diacritics auditor. |
| `list_meters_and_rules` | Inspect all 16 meters or a specific meter's feet and example. |
