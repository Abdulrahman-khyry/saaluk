(() => {
  "use strict";

  const MODES = ["poetry", "chat", "base"];

  const state = {
    ready: false,
    loading: false,
    generating: false,
    mode: "poetry", // "poetry" | "chat" | "base"
    baseAvailable: null,
    chatAvailable: null,
    chatConfig: null,
    history: [], // [{role: 'user'|'assistant', content: string}]
    abortController: null,
    statusTimer: null,
  };

  const $ = (id) => document.getElementById(id);

  const els = {
    sidebar: $("sidebar"),
    openSidebarBtn: $("openSidebarBtn"),
    closeSidebarBtn: $("closeSidebarBtn"),
    statusBadge: $("statusBadge"),
    statusBadgeText: $("statusBadgeText"),
    statusError: $("statusError"),
    metaFile: $("metaFile"),
    metaParams: $("metaParams"),
    metaDevice: $("metaDevice"),
    metaBase: $("metaBase"),
    metaChat: $("metaChat"),
    metaVocab: $("metaVocab"),
    messages: $("messages"),
    emptyState: $("emptyState"),
    chatForm: $("chatForm"),
    promptInput: $("promptInput"),
    sendBtn: $("sendBtn"),
    stopBtn: $("stopBtn"),
    meterSelect: $("meterSelect"),
    rawiSelect: $("rawiSelect"),
    baytsInput: $("baytsInput"),
    baytsVal: $("baytsVal"),
    tempInput: $("tempInput"),
    tempVal: $("tempVal"),
    activeGuardrailsLine: $("activeGuardrailsLine"),
    themeToggleBtn: $("themeToggleBtn"),
    clearChatBtn: $("clearChatBtn"),
    exportChatBtn: $("exportChatBtn"),
    limitsModal: $("limitsModal"),
    loaderModal: $("loaderModal"),
    openLimitsBtn: $("openLimitsBtn"),
    limitsTopBtn: $("limitsTopBtn"),
    bannerLimitsBtn: $("bannerLimitsBtn"),
    openLoaderBtn: $("openLoaderBtn"),
    modePoetryBtn: $("modePoetryBtn"),
    modeChatBtn: $("modeChatBtn"),
    modeBaseBtn: $("modeBaseBtn"),
    baseBanner: $("baseBanner"),
    baseBannerBackBtn: $("baseBannerBackBtn"),
    chatBanner: $("chatBanner"),
    chatBannerBackBtn: $("chatBannerBackBtn"),
    maxTokInput: $("maxTokInput"),
    maxTokVal: $("maxTokVal"),
    chatMaxTokInput: $("chatMaxTokInput"),
    chatMaxTokVal: $("chatMaxTokVal"),
    topbarTitle: $("topbarTitle"),
    topbarNotice: $("topbarNotice"),
    settingsTitle: $("settingsTitle"),
    emptyTitle: $("emptyTitle"),
    emptyDesc: $("emptyDesc"),
    benchmarksGrid: $("benchmarksGrid"),
    honestLimitsList: $("honestLimitsList"),
    modelPathInput: $("modelPathInput"),
    tokPathInput: $("tokPathInput"),
    deviceSelect: $("deviceSelect"),
    dtypeSelect: $("dtypeSelect"),
    browseModelBtn: $("browseModelBtn"),
    browseTokBtn: $("browseTokBtn"),
    confirmLoadBtn: $("confirmLoadBtn"),
    loaderError: $("loaderError"),
  };

  function getConfig() {
    const mode = state.mode;
    let maxNew;
    if (mode === "chat") {
      maxNew = parseInt(els.chatMaxTokInput.value, 10);
    } else {
      maxNew = parseInt(els.maxTokInput.value, 10);
    }
    return {
      mode,
      meter: els.meterSelect.value,
      rawi: els.rawiSelect.value,
      bayts: parseInt(els.baytsInput.value, 10),
      max_new_tokens: maxNew,
      temperature: parseFloat(els.tempInput.value),
    };
  }

  function syncControlLabels() {
    const cfg = getConfig();
    els.tempVal.textContent = parseFloat(els.tempInput.value).toFixed(2);
    els.baytsVal.textContent = String(parseInt(els.baytsInput.value, 10));
    els.maxTokVal.textContent = String(parseInt(els.maxTokInput.value, 10));
    if (els.chatMaxTokVal) {
      els.chatMaxTokVal.textContent = String(parseInt(els.chatMaxTokInput.value, 10));
    }
    if (state.mode === "chat") {
      const cc = state.chatConfig || {
        temperature: 0.5,
        top_p: 0.85,
        top_k: 40,
        repetition_penalty: 1.12,
        no_repeat_ngram_size: 4,
      };
      els.activeGuardrailsLine.textContent =
        `chat · temp ${Number(cc.temperature).toFixed(2)} · top_p ${cc.top_p} · top_k ${cc.top_k} · ` +
        `rep ${cc.repetition_penalty} · no-repeat ${cc.no_repeat_ngram_size}-gram · ≤ ${cfg.max_new_tokens} tok`;
    } else if (state.mode === "base") {
      els.activeGuardrailsLine.textContent =
        `base · إكمال نصي خام · حتى ${cfg.max_new_tokens} توكن · temp ${cfg.temperature.toFixed(2)}`;
    } else {
      els.activeGuardrailsLine.textContent =
        `${cfg.meter} · rawi ${cfg.rawi} · ${cfg.bayts} bayts · temp ${cfg.temperature.toFixed(2)}`;
    }
  }

  function setMode(mode) {
    if (!MODES.includes(mode)) mode = "poetry";
    state.mode = mode;
    const isPoetry = mode === "poetry";
    const isChat = mode === "chat";
    const isBase = mode === "base";
    document.body.classList.toggle("mode-poetry", isPoetry);
    document.body.classList.toggle("mode-chat", isChat);
    document.body.classList.toggle("mode-base", isBase);

    [
      ["poetry", els.modePoetryBtn],
      ["chat", els.modeChatBtn],
      ["base", els.modeBaseBtn],
    ].forEach(([m, btn]) => {
      if (!btn) return;
      const active = m === mode;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    });

    document.querySelectorAll(".poem-only").forEach((node) => {
      node.classList.toggle("hidden", !isPoetry);
    });
    document.querySelectorAll(".base-only").forEach((node) => {
      node.classList.toggle("hidden", !isBase);
    });
    document.querySelectorAll(".chat-only").forEach((node) => {
      node.classList.toggle("hidden", !isChat);
    });
    document.querySelectorAll(".poetry-base-only").forEach((node) => {
      node.classList.toggle("hidden", isChat);
    });

    if (isPoetry) {
      els.promptInput.placeholder = "اضغط توليد، أو اكتب أي شيء (لا يؤثر في القصيدة)...";
      els.sendBtn.textContent = "توليد";
      els.clearChatBtn.textContent = "قصيدة جديدة";
      els.clearChatBtn.title = "بدء قصيدة جديدة";
      els.emptyTitle.textContent = "أهلاً بك في صعلوك المحلي 127M";
      els.emptyDesc.innerHTML =
        "نموذج شعر عربي بُني من الصفر (<strong>127.42M</strong> معلمة) " +
        "بضبط شعري (<code>v25_phase3_ep2.pt</code>) وتشغيل محلي كامل بخصوصية تامة.";
      els.topbarTitle.textContent = "شعر محلي خاص 100%";
      els.topbarNotice.innerHTML =
        "v2.5 · <strong>127M</strong> معلمة · أبيات موزونة مقفاة مشكّلة مع منع الإقواء والإيطاء، والمعنى متفاوت";
      els.settingsTitle.textContent = "إعدادات القصيدة";
    } else if (isChat) {
      els.promptInput.placeholder = "اكتب سؤالك أو رسالتك للمساعد...";
      els.sendBtn.textContent = "إرسال";
      els.clearChatBtn.textContent = "محادثة جديدة";
      els.clearChatBtn.title = "بدء محادثة جديدة";
      els.emptyTitle.textContent = "أهلاً بك في مساعد المحادثة العربي المحلي";
      els.emptyDesc.innerHTML =
        "نسخة الشات (<code>v25_chat_v2_ep3.pt</code>) من النموذج العربي المحلي " +
        "(<strong>127.42M</strong> معلمة) بإعدادات توليد ثابتة ضد التكرار، وتشغيل محلي بخصوصية تامة.";
      els.topbarTitle.textContent = "محادثة محلية خاصة 100%";
      els.topbarNotice.innerHTML =
        "v2.5 · <strong>127M</strong> معلمة · نسخة الشات <code>v25_chat_v2_ep3.pt</code> · إعدادات توليد ثابتة";
      els.settingsTitle.textContent = "إعدادات الشات";
    } else {
      els.promptInput.placeholder = "اكتب بداية النص... والنموذج (نسخة base) هيكمّله كما هو";
      els.sendBtn.textContent = "إكمال";
      els.clearChatBtn.textContent = "مسح";
      els.clearChatBtn.title = "مسح المحادثة";
      els.emptyTitle.textContent = "نسخة base — إكمال نصي خام (قبل Chat SFT)";
      els.emptyDesc.innerHTML =
        "نسخة <strong>base</strong> الأقوى (<code>v25_phase2_r2_end.pt</code>): " +
        "اكتب بداية النص والنموذج يكمّله بحرّية بدون وزن ولا قافية ولا تحقق عروضي.";
      els.topbarTitle.textContent = "إكمال نصي خام محلي 100%";
      els.topbarNotice.innerHTML =
        "v2.5 · <strong>127M</strong> معلمة · نسخة base <code>v25_phase2_r2_end.pt</code> (قبل Chat SFT)";
      els.settingsTitle.textContent = "إعدادات نسخة base";
    }
    syncControlLabels();
  }

  function modeAvailable(mode) {
    if (mode === "poetry") return true;
    if (mode === "chat") return state.chatAvailable !== false;
    if (mode === "base") return state.baseAvailable !== false;
    return false;
  }

  function requestMode(mode) {
    if (!modeAvailable(mode)) {
      const isChat = mode === "chat";
      const missing = isChat ? "v25_chat_v2_ep3.pt" : "v25_phase2_r2_end.pt";
      const label = isChat ? "نسخة الشات" : "نسخة base";
      els.loaderError.textContent =
        `أوزان ${label} غير موجودة (ضع ${missing} داخل مجلد model/ ثم أعد التحميل).`;
      els.loaderError.classList.remove("hidden");
      openModal(els.loaderModal);
      return;
    }
    setMode(mode);
  }

  function openModal(el) {
    el.classList.remove("hidden");
  }

  function closeModal(el) {
    el.classList.add("hidden");
  }

  function basename(pathStr) {
    if (!pathStr) return "—";
    const parts = pathStr.replace(/\\/g, "/").split("/");
    return parts[parts.length - 1] || pathStr;
  }

  function formatStopReason(reason) {
    if (reason === "cancelled") return "أوقفه المستخدم";
    if (reason === "complete") return "اكتملت القصيدة";
    return reason ? "انتهت القصيدة" : "اكتملت القصيدة";
  }

  function formatBaseStop(reason) {
    if (reason === "cancelled") return "أوقفه المستخدم";
    if (reason === "eos") return "اكتمل النص";
    if (reason === "max_tokens") return "وصل الحد الأقصى";
    return reason || "انتهى";
  }

  function formatChatStop(reason) {
    if (reason === "cancelled") return "أوقفه المستخدم";
    if (reason === "eos") return "اكتمل الرد";
    if (reason === "max_tokens") return "وصل الحد الأقصى";
    if (reason === "stop_string" || reason === "stop_token") return "توقف عند نهاية الرد";
    return reason || "انتهى";
  }

  function renderMetadata(meta) {
    if (!meta) return;
    if (meta.benchmarks && els.benchmarksGrid.childElementCount === 0) {
      els.benchmarksGrid.innerHTML = "";
      for (const [k, v] of Object.entries(meta.benchmarks)) {
        const tile = document.createElement("div");
        tile.className = "metric-tile";
        tile.innerHTML = `<span>${escapeHtml(k)}</span><strong>${escapeHtml(String(v))}</strong>`;
        els.benchmarksGrid.appendChild(tile);
      }
    }
    if (Array.isArray(meta.honest_limits) && els.honestLimitsList.childElementCount === 0) {
      els.honestLimitsList.innerHTML = "";
      for (const line of meta.honest_limits) {
        const li = document.createElement("li");
        li.textContent = line;
        els.honestLimitsList.appendChild(li);
      }
    }
  }

  function escapeHtml(str) {
    return str
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  async function refreshStatus() {
    try {
      const res = await fetch("/api/status", { cache: "no-store" });
      if (!res.ok) return;
      const data = await res.json();
      state.ready = Boolean(data.ready);
      state.loading = Boolean(data.loading);

      renderMetadata(data.metadata);

      if (data.base) {
        state.baseAvailable = Boolean(data.base.available);
        if (els.modeBaseBtn) {
          els.modeBaseBtn.title = state.baseAvailable
            ? "نسخة base قبل Chat SFT — إكمال نصي خام (v25_phase2_r2_end.pt)"
            : "أوزان نسخة base غير موجودة (ضع v25_phase2_r2_end.pt داخل مجلد model/)";
          els.modeBaseBtn.classList.toggle("unavailable", !state.baseAvailable);
        }
        if (els.metaBase) {
          els.metaBase.textContent = state.baseAvailable ? basename(data.base.path) : "غير متاحة";
          els.metaBase.title = data.base.path || "";
        }
      }
      if (data.chat) {
        state.chatAvailable = Boolean(data.chat.available);
        state.chatConfig = data.chat.generation_config || null;
        if (els.modeChatBtn) {
          els.modeChatBtn.title = state.chatAvailable
            ? "نسخة الشات v25_chat_v2_ep3.pt — محادثة عربية عامة بإعدادات توليد ثابتة"
            : "أوزان نسخة الشات غير موجودة (ضع v25_chat_v2_ep3.pt داخل مجلد model/)";
          els.modeChatBtn.classList.toggle("unavailable", !state.chatAvailable);
        }
        if (els.metaChat) {
          els.metaChat.textContent = state.chatAvailable ? basename(data.chat.path) : "غير متاحة";
          els.metaChat.title = data.chat.path || "";
        }
        syncControlLabels();
      }

      if (data.detected_paths) {
        if (!els.modelPathInput.value && data.detected_paths.model_path) {
          els.modelPathInput.value = data.detected_paths.model_path;
        }
        if (!els.tokPathInput.value && data.detected_paths.tokenizer_path) {
          els.tokPathInput.value = data.detected_paths.tokenizer_path;
        }
      }

      els.statusBadge.classList.remove("ready", "loading", "error");
      if (state.loading) {
        els.statusBadge.classList.add("loading");
        els.statusBadgeText.textContent = "جارٍ التحميل...";
      } else if (state.ready) {
        els.statusBadge.classList.add("ready");
        els.statusBadgeText.textContent = "جاهز محلياً";
      } else {
        els.statusBadge.classList.add("error");
        els.statusBadgeText.textContent = "بانتظار الملفات";
      }

      if (data.model) {
        els.metaFile.textContent = `${basename(data.model.model_path)} (${data.model.file_size_mb} MB)`;
        els.metaFile.title = data.model.model_path;
        els.metaParams.textContent = `${(data.model.total_params / 1e6).toFixed(2)}M`;
        els.metaDevice.textContent = `${data.model.device.toUpperCase()} · ${data.model.source_dtype}→${data.model.runtime_dtype}`;
      }
      if (data.tokenizer && data.tokenizer.vocab_size) {
        els.metaVocab.textContent = data.tokenizer.vocab_size.toLocaleString("en-US");
      }

      if (data.error && !state.ready) {
        els.statusError.textContent = data.error;
        els.statusError.classList.remove("hidden");
      } else {
        els.statusError.classList.add("hidden");
      }

      // Poll fast while initial background load is running
      if (state.loading) {
        clearTimeout(state.statusTimer);
        state.statusTimer = setTimeout(refreshStatus, 1000);
      }
    } catch (_err) {
      els.statusBadge.classList.remove("ready", "loading");
      els.statusBadge.classList.add("error");
      els.statusBadgeText.textContent = "تعذر الاتصال";
    }
  }

  function appendMessage(role, initialText = "") {
    els.emptyState.classList.add("hidden");

    const row = document.createElement("div");
    row.className = `msg-row ${role}`;

    const avatar = document.createElement("div");
    avatar.className = "msg-avatar";
    avatar.textContent = role === "user" ? "أنت" : "ض";

    const bubble = document.createElement("div");
    bubble.className = "msg-bubble";

    const content = document.createElement("div");
    content.className = "msg-content";
    content.textContent = initialText;
    bubble.appendChild(content);

    let footerMeta = null;
    if (role === "assistant") {
      content.classList.add("streaming");
      const footer = document.createElement("div");
      footer.className = "msg-footer";

      footerMeta = document.createElement("span");
      footerMeta.textContent = "جارٍ التوليد...";

      const copyBtn = document.createElement("button");
      copyBtn.type = "button";
      copyBtn.className = "copy-btn";
      copyBtn.textContent = "نسخ";
      copyBtn.addEventListener("click", async () => {
        try {
          await navigator.clipboard.writeText(content.textContent || "");
          copyBtn.textContent = "تم النسخ ✓";
          setTimeout(() => { copyBtn.textContent = "نسخ"; }, 1400);
        } catch (_e) {
          copyBtn.textContent = "تعذر النسخ";
        }
      });

      footer.appendChild(footerMeta);
      footer.appendChild(copyBtn);
      bubble.appendChild(footer);
    }

    if (role === "user") {
      row.appendChild(avatar);
      row.appendChild(bubble);
    } else {
      row.appendChild(bubble);
      row.appendChild(avatar);
    }

    els.messages.appendChild(row);
    scrollToBottom();
    return { row, content, footerMeta };
  }

  function scrollToBottom() {
    els.messages.scrollTop = els.messages.scrollHeight;
  }

  function setGeneratingUI(active) {
    state.generating = active;
    els.sendBtn.classList.toggle("hidden", active);
    els.stopBtn.classList.toggle("hidden", !active);
    els.promptInput.disabled = active;
  }

  async function sendMessage(text) {
    if (state.generating) return;
    const cfgNow = getConfig();
    let defaultPrompt;
    if (state.mode === "base") {
      defaultPrompt = "قال الشاعر:";
    } else if (state.mode === "chat") {
      defaultPrompt = "مرحباً";
    } else {
      defaultPrompt = `قصيدة ${cfgNow.bayts} أبيات · ${cfgNow.meter} · قافية ${cfgNow.rawi}`;
    }
    const clean = text.trim() || defaultPrompt;

    if (!state.ready) {
      openModal(els.loaderModal);
      return;
    }

    const historySnapshot = state.history.slice();
    appendMessage("user", clean);
    els.promptInput.value = "";
    autoResizeTextarea();

    const asst = appendMessage("assistant", "");
    asst.footerMeta.textContent = "جارٍ التوليد...";
    setGeneratingUI(true);

    const controller = new AbortController();
    state.abortController = controller;
    let accumulated = "";

    try {
      const response = await fetch("/api/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: clean,
          history: historySnapshot,
          config: getConfig(),
        }),
        signal: controller.signal,
      });

      if (!response.ok) {
        const err = await response.json().catch(() => ({ error: `HTTP ${response.status}` }));
        throw new Error(err.error || "فشل التوليد");
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        let sepIndex;
        while ((sepIndex = buffer.indexOf("\n\n")) !== -1) {
          const rawEvent = buffer.slice(0, sepIndex).trim();
          buffer = buffer.slice(sepIndex + 2);
          if (!rawEvent.startsWith("data:")) continue;
          const payloadStr = rawEvent.slice(5).trim();
          if (!payloadStr) continue;

          const ev = JSON.parse(payloadStr);
          if (ev.type === "token") {
            accumulated += ev.delta || "";
            asst.content.textContent = accumulated;
            scrollToBottom();
          } else if (ev.type === "replace") {
            accumulated = ev.text || "";
            asst.content.textContent = accumulated;
            scrollToBottom();
          } else if (ev.type === "done") {
            accumulated = ev.text || accumulated;
            asst.content.textContent = accumulated || "(رد فارغ)";
            asst.content.classList.remove("streaming");
            if (ev.mode === "base") {
              asst.footerMeta.textContent =
                `${ev.tokens} توكن · ${ev.elapsed_s}ث · نسخة base · ${formatBaseStop(ev.stop_reason)}`;
            } else if (ev.mode === "chat") {
              asst.footerMeta.textContent =
                `${ev.tokens} توكن · ${ev.elapsed_s}ث · شات · ${formatChatStop(ev.stop_reason)}`;
            } else {
              asst.footerMeta.textContent =
                `${ev.bayts} بيت · ${ev.meter} · قافية ${ev.rawi} · ${ev.elapsed_s}ث · ${formatStopReason(ev.stop_reason)}`;
            }
          } else if (ev.type === "error") {
            throw new Error(ev.message || "حدث خطأ أثناء التوليد");
          }
        }
      }

      asst.content.classList.remove("streaming");
      state.history.push({ role: "user", content: clean });
      state.history.push({ role: "assistant", content: accumulated });
    } catch (err) {
      asst.content.classList.remove("streaming");
      if (err && err.name === "AbortError") {
        asst.footerMeta.textContent = "تم إيقاف التوليد";
      } else {
        asst.content.textContent = `خطأ: ${err.message || err}`;
        asst.footerMeta.textContent = "فشل الطلب";
      }
    } finally {
      state.abortController = null;
      setGeneratingUI(false);
      els.promptInput.focus();
    }
  }

  async function stopGeneration() {
    try {
      await fetch("/api/stop", { method: "POST" });
    } catch (_e) {
      // ignore
    }
    if (state.abortController) {
      state.abortController.abort();
    }
  }

  function autoResizeTextarea() {
    els.promptInput.style.height = "auto";
    els.promptInput.style.height = `${Math.min(160, els.promptInput.scrollHeight)}px`;
  }

  function exportChat() {
    if (state.history.length === 0) return;
    const modeLabel = state.mode === "chat" ? "المحادثة" : state.mode === "base" ? "إكمال base" : "القصائد";
    const answerLabel = state.mode === "chat" ? "الرد" : state.mode === "base" ? "الإكمال" : "النص";
    const lines = [
      `# سجل ${modeLabel} — Sa'luk v2.5`,
      "",
    ];
    for (const item of state.history) {
      const label = item.role === "user" ? "الطلب" : answerLabel;
      lines.push(`**${label}:**\n${item.content}\n`);
    }
    const blob = new Blob([lines.join("\n")], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `arabic-poetry-${state.mode}-${new Date().toISOString().slice(0, 10)}.md`;
    a.click();
    URL.revokeObjectURL(url);
  }

  async function pickFile(kind, targetInput) {
    try {
      const res = await fetch("/api/pick-file", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ kind }),
      });
      const data = await res.json();
      if (data.path) {
        targetInput.value = data.path;
      } else if (!data.supported) {
        els.loaderError.textContent = "متصفح الملفات الأصلي غير متاح في وضع المتصفح — الصق المسار مباشرة.";
        els.loaderError.classList.remove("hidden");
      }
    } catch (_e) {
      // ignore
    }
  }

  async function loadModelFromModal() {
    const model_path = els.modelPathInput.value.trim();
    const tokenizer_path = els.tokPathInput.value.trim();
    if (!model_path || !tokenizer_path) {
      els.loaderError.textContent = "يرجى إدخال مسار ملف أوزان الشعر ومسار ملف التوكنايزر.";
      els.loaderError.classList.remove("hidden");
      return;
    }

    els.loaderError.classList.add("hidden");
    els.confirmLoadBtn.disabled = true;
    els.confirmLoadBtn.textContent = "جارٍ التحميل...";

    try {
      const res = await fetch("/api/load", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model_path,
          tokenizer_path,
          device: els.deviceSelect.value,
          dtype: els.dtypeSelect.value,
        }),
      });
      const data = await res.json();
      if (!res.ok || !data.ok) {
        throw new Error(data.error || "فشل تحميل النموذج");
      }
      await refreshStatus();
      closeModal(els.loaderModal);
    } catch (err) {
      els.loaderError.textContent = err.message || String(err);
      els.loaderError.classList.remove("hidden");
    } finally {
      els.confirmLoadBtn.disabled = false;
      els.confirmLoadBtn.textContent = "تحميل النموذج الآن";
    }
  }

  // ===== Event Wiring =====
  els.chatForm.addEventListener("submit", (e) => {
    e.preventDefault();
    sendMessage(els.promptInput.value);
  });

  els.promptInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage(els.promptInput.value);
    }
  });

  els.promptInput.addEventListener("input", autoResizeTextarea);
  els.stopBtn.addEventListener("click", stopGeneration);

  [els.tempInput, els.baytsInput, els.maxTokInput, els.chatMaxTokInput].forEach((inp) => {
    if (inp) inp.addEventListener("input", syncControlLabels);
  });
  [els.meterSelect, els.rawiSelect].forEach((inp) => {
    inp.addEventListener("change", syncControlLabels);
  });

  document.querySelectorAll(".starter-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      els.meterSelect.value = chip.dataset.meter;
      syncControlLabels();
      sendMessage("");
    });
  });
  document.querySelectorAll(".chat-starter-chip").forEach((chip) => {
    chip.addEventListener("click", () => sendMessage(chip.dataset.prompt || ""));
  });

  els.clearChatBtn.addEventListener("click", () => {
    if (state.generating) stopGeneration();
    state.history = [];
    els.messages.querySelectorAll(".msg-row").forEach((n) => n.remove());
    els.emptyState.classList.remove("hidden");
  });

  els.exportChatBtn.addEventListener("click", exportChat);

  els.themeToggleBtn.addEventListener("click", () => {
    const html = document.documentElement;
    const next = html.getAttribute("data-theme") === "dark" ? "light" : "dark";
    html.setAttribute("data-theme", next);
    els.themeToggleBtn.textContent = next === "dark" ? "☀" : "☾";
  });

  els.openLimitsBtn.addEventListener("click", () => openModal(els.limitsModal));
  els.limitsTopBtn.addEventListener("click", () => openModal(els.limitsModal));
  els.bannerLimitsBtn.addEventListener("click", () => openModal(els.limitsModal));
  els.openLoaderBtn.addEventListener("click", () => openModal(els.loaderModal));
  els.modePoetryBtn.addEventListener("click", () => requestMode("poetry"));
  els.modeChatBtn.addEventListener("click", () => requestMode("chat"));
  els.modeBaseBtn.addEventListener("click", () => requestMode("base"));
  els.baseBannerBackBtn.addEventListener("click", () => requestMode("poetry"));
  els.chatBannerBackBtn.addEventListener("click", () => requestMode("poetry"));

  document.querySelectorAll("[data-close-modal]").forEach((btn) => {
    btn.addEventListener("click", () => closeModal($(btn.dataset.closeModal)));
  });

  [els.limitsModal, els.loaderModal].forEach((modal) => {
    modal.addEventListener("click", (e) => {
      if (e.target === modal) closeModal(modal);
    });
  });

  els.browseModelBtn.addEventListener("click", () => pickFile("model", els.modelPathInput));
  els.browseTokBtn.addEventListener("click", () => pickFile("tokenizer", els.tokPathInput));
  els.confirmLoadBtn.addEventListener("click", loadModelFromModal);

  els.openSidebarBtn.addEventListener("click", () => els.sidebar.classList.add("open"));
  els.closeSidebarBtn.addEventListener("click", () => els.sidebar.classList.remove("open"));

  // Initial sync
  setMode("poetry");
  refreshStatus();
})();
