# Sa'luk Al-Khalil v3 + Nahw & Sarf MCP Server & AI Plugin

Zero-dependency **Model Context Protocol (MCP)** server + Agent Skill + Anti-Loop Batch Tournament + Slash Commands bundle that gives any AI agent (**OpenCode, Claude Desktop, Claude Code, Cursor, Antigravity, Gemini CLI, Windsurf, VS Code, Fanar Agents**) deterministic mastery over:

- **Anti-Loop Batch Tournament (`evaluate_candidates`):** The LLM drafts 6–8 eloquent candidates in ONE turn; the engine scores, punishes broken meter/Qafiya/Nahw/Sarf AND robotic AI cliché filler (ركاكة), maps syllables word-by-word (`sadr_words`/`ajuz_words`), harvests valid sadrs, and returns the winning verse in <10 ms (hard 3-round cap — zero infinite loops, stronger poetry!).
- **All 16 classical Al-Khalil meters** & the **5 Khalil circles**
- **Strict `(arud, darb)` rules**, genuine **Tasri'**, and **dual-mode zihafat** (`classical` vs `strict`)
- **9-gate full-poem verification** (meter/variant unity, darb unity, rawi unity, iqwaa, sinad al-ridf, sinad al-tasis, itaa, ha-wasl, Nahw/Sarf/diacritics)
- **Classical Arabic Nahw, Sarf & diacritic integrity auditor** (100/100 zero false positives on classical masterpieces)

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
