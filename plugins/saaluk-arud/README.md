# Sa'luk Al-Khalil v3 + Nahw & Sarf MCP Server & AI Plugin

Zero-dependency **Model Context Protocol (MCP)** server + Agent Skill + Anti-Loop Batch Tournament + Slash Commands bundle that gives any AI agent (**OpenCode, Claude Desktop, Claude Code, Cursor, Antigravity, Gemini CLI, Windsurf, VS Code, Fanar Agents**) deterministic mastery over:

- **Instant Whole-Poem & Single-Bayt Batch Tournament (`evaluate_candidates`):** The LLM drafts 4–6 eloquent candidates (single bayt) or 12–24 diverse bayts (`target_count: N`) in ONE turn; the engine scores prosody, Qafiya, Nahw/Sarf, meter musicality (penalizing Rajaz-heavy Kamil / Wafir over-asb), anti-rakaka cliché filler, AND rejects template cloning & Itaa in <15 ms — returning `selected_poem`, `best_valid_sadrs`, `closest_failures`, and word-by-word syllable maps (`sadr_words`/`ajuz_words`).
- **All 16 classical Al-Khalil meters** & the **5 Khalil circles**
- **Strict `(arud, darb)` rules**, genuine **Tasri'**, and **dual-mode zihafat** (`classical` vs `strict`)
- **11-gate full-poem verification** (meter/variant unity, darb unity, rawi unity, no iqwaa, no sinad al-ridf, no sinad al-tasis, no itaa — including verb-prefix/hollow/doubled/stacked-clitic/pronoun normalization, ha-wasl unity, Nahw/Sarf/diacritics, no template cloning, and no sinad al-tawjih in strict mode)
- **Classical Arabic Nahw, Sarf & diacritic integrity auditor** (0% false positives across all 128 classical masterpieces)

**Requirements:** Python 3.10+ only — **zero `torch`, zero GPU, zero third-party packages required!**

## Quick Setup

### Option 1: OpenCode (with `/poem` and `/arud` Slash Commands!)
1. Copy `saaluk-arud/` to `~/.config/opencode/saaluk-arud/`.
2. Copy `commands/poem.md` and `commands/arud.md` to `~/.config/opencode/commands/` so you can invoke `/poem ...` and `/arud ...` directly!
3. Copy `configs/opencode.json` to `~/.config/opencode/opencode.json` (and replace `/ABSOLUTE/PATH/TO/` with your path).

### Option 2: Standalone MCP (Claude Desktop / Cursor / Gemini CLI / VS Code)
Point your MCP client at the bundled self-contained `server/saaluk_arud_mcp.py`:

```json
{
  "mcpServers": {
    "saaluk-arud-mcp": {
      "command": "python",
      "args": ["/ABSOLUTE/PATH/TO/saaluk-arud/server/saaluk_arud_mcp.py"],
      "env": {
        "PYTHONUTF8": "1"
      }
    }
  }
}
```

### Option 3: From the `saaluk` repository / Python package
```bash
python -m arabic_poetry.mcp_server
```

### Option 4: Antigravity Plugin (1-Folder Install)
Copy `saaluk-arud/` into `~/.gemini/config/plugins/saaluk-arud/` (Windows: `%USERPROFILE%\.gemini\config\plugins\saaluk-arud\`), update the path in `mcp_config.json`, and enable **Sa'luk Al-Khalil Arud & Nahw** in **Customizations → Plugins**.

Ready-to-copy client templates are included in `configs/` (`opencode.json`, `claude_desktop_config.json`, `cursor_mcp.json`, `gemini_cli_settings.json`, `vscode_mcp.json`).
