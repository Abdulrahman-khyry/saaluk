# Sa'luk Al-Khalil v3 + Nahw & Sarf MCP Server & AI Plugin

Zero-dependency **Model Context Protocol (MCP)** server + Agent Skill + Rules bundle that gives any AI agent (**Claude Desktop, Claude Code, Cursor, Antigravity, Gemini CLI, Windsurf, VS Code, Fanar Agents**) deterministic mastery over:

- **All 16 classical Al-Khalil meters** & the **5 Khalil circles**
- **Strict `(arud, darb)` rules**, genuine **Tasri'**, and **dual-mode zihafat** (`classical` vs `strict`)
- **9-gate full-poem verification** (meter/variant unity, darb unity, rawi unity, iqwaa, sinad al-ridf, sinad al-tasis, itaa, ha-wasl, Nahw/Sarf/diacritics)
- **Classical Arabic Nahw, Sarf & diacritic integrity auditor** (100/100 zero false positives on classical masterpieces)
- **Foot-by-foot repair blueprints** (`diagnose_and_guide_repair`) so any LLM can iteratively compose and fix poetry to 100% metrical perfection

**Requirements:** Python 3.10+ only — **zero `torch`, zero GPU, zero third-party packages required!**

## Quick Setup

### Option 1: Standalone (Zero `pip install`)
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

### Option 2: From the `saaluk` repository / Python package
```json
{
  "mcpServers": {
    "saaluk-arud-mcp": {
      "command": "python",
      "args": ["-m", "arabic_poetry.mcp_server"],
      "env": {
        "PYTHONUTF8": "1"
      }
    }
  }
}
```

### Option 3: Antigravity Plugin (1-Folder Install)
Copy this entire `saaluk-arud/` folder into `~/.gemini/config/plugins/saaluk-arud/` (Windows: `%USERPROFILE%\.gemini\config\plugins\saaluk-arud\`), update the path in `mcp_config.json`, and enable **Sa'luk Al-Khalil Arud & Nahw** in **Customizations → Plugins**.

Ready-to-copy client templates are included in `configs/` (`claude_desktop_config.json`, `cursor_mcp.json`, `gemini_cli_settings.json`, `vscode_mcp.json`).
