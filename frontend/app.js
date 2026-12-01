/* Pitch Accent Trainer — dependency-free frontend. Talks to the backend on :8000. */
(() => {
  "use strict";

  // ------------------------------------------------------------------ storage
  const store = {
    get(k, d) { try { const v = localStorage.getItem("jpt." + k); return v === null ? d : v; } catch { return d; } },
    set(k, v) { try { localStorage.setItem("jpt." + k, v); } catch { /* private mode */ } },
    del(k) { try { localStorage.removeItem("jpt." + k); } catch { /* ignore */ } },
  };
  // The UI server reverse-proxies /api to the backend, so the API lives on the
  // page's own origin (works unchanged behind Pangolin / any TLS proxy).
  // Override in Settings to talk to a backend directly (e.g. http://host:8000).
  const defaultApi = () => (location.protocol.startsWith("http") ? location.origin : "http://localhost:8000");

  // ------------------------------------------------------------------ i18n
  const I18N = {
    en: {
      appName: "Pitch Accent Trainer", apiUrl: "Backend API URL", save: "Save", reset: "Reset",
      audioQuality: "Audio quality", qOpus: "Data Saver (Opus 24 kbps)", qWav: "Standard (16 kHz Mono WAV)",
      ownWord: "Practice your own word", accent: "Accent", auto: "auto", use: "Use",
      listen: "Listen", slow: "Slow", record: "Record", stop: "Stop", scoring: "Scoring…",
      pitch: "Pitch", kana: "Kana", length: "Length",
      targetPitch: "Target pitch", yourPitchGood: "Your pitch (ok)", yourPitchBad: "Your pitch (off)",
      playMine: "▶ My recording", footer: "100 % local · deterministic acoustic scoring · no cloud, no LLM",
      heard: "Heard", soundedLike: "Your pitch sounded like", morae: "morae",
      types: { heiban: "heiban", atamadaka: "atamadaka", nakadaka: "nakadaka", odaka: "odaka" },
      apiOk: "API online", apiDown: "API offline", vvOn: "VOICEVOX", vvOff: "pyopenjtalk voice",
      asrReady: "ASR ready", asrLoading: "ASR loading…", asrOff: "ASR off",
      insecure: "The microphone only works on HTTPS or localhost. Open the app through its Pangolin https:// hostname (or another TLS proxy) or via localhost.",
      micDenied: "Microphone access was denied.", micError: "Could not start recording: ",
      requestFailed: "Request failed: ", noAccentSel: "auto", saySay: "Say:",
      engine: "Reference voice", uploaded: "Uploaded", checkingKana: "Checking kana…", dataSaverFallback: "Opus not supported by this browser — using WAV.",
    },
    de: {
      appName: "Tonhöhenakzent-Trainer", apiUrl: "Backend-API-URL", save: "Speichern", reset: "Zurücksetzen",
      audioQuality: "Audioqualität", qOpus: "Datensparmodus (Opus 24 kbps)", qWav: "Standard (16 kHz Mono WAV)",
      ownWord: "Eigenes Wort üben", accent: "Akzent", auto: "auto", use: "Übernehmen",
      listen: "Anhören", slow: "Langsam", record: "Aufnehmen", stop: "Stopp", scoring: "Bewerte…",
      pitch: "Tonhöhe", kana: "Kana", length: "Länge",
      targetPitch: "Ziel-Tonhöhe", yourPitchGood: "Deine Tonhöhe (ok)", yourPitchBad: "Deine Tonhöhe (daneben)",
      playMine: "▶ Meine Aufnahme", footer: "100 % lokal · deterministische akustische Bewertung · keine Cloud, kein LLM",
      heard: "Gehört", soundedLike: "Deine Tonhöhe klang wie", morae: "Moren",
      types: { heiban: "Heiban", atamadaka: "Atamadaka", nakadaka: "Nakadaka", odaka: "Odaka" },
      apiOk: "API online", apiDown: "API offline", vvOn: "VOICEVOX", vvOff: "pyopenjtalk-Stimme",
      asrReady: "ASR bereit", asrLoading: "ASR lädt…", asrOff: "ASR aus",
      insecure: "Das Mikrofon funktioniert nur über HTTPS oder localhost. Öffne die App über ihren Pangolin-https://-Hostnamen (oder einen anderen TLS-Proxy) oder über localhost.",
      micDenied: "Der Mikrofonzugriff wurde verweigert.", micError: "Aufnahme konnte nicht starten: ",
      requestFailed: "Anfrage fehlgeschlagen: ", noAccentSel: "auto", saySay: "Sprich:",
      engine: "Referenzstimme", uploaded: "Hochgeladen", checkingKana: "Prüfe Kana…", dataSaverFallback: "Opus wird von diesem Browser nicht unterstützt — nutze WAV.",
    },
  };

  // ------------------------------------------------------------------ state
  const state = {
    lang: store.get("lang", (navigator.language || "en").toLowerCase().startsWith("de") ? "de" : "en"),
    api: store.get("api", defaultApi()),
    quality: store.get("quality", "opus"),
    data: null, category: null, pair: null, wordIdx: 0,
    target: null,      // {text, accent, reading, particle, meaning?}
    recording: null, lastResult: null, lastBlobUrl: null, scoreSeq: 0,
    health: null, ttsCache: new Map(),
  };
  const t = (k) => (I18N[state.lang][k] ?? I18N.en[k] ?? k);
  const $ = (s) => document.querySelector(s);
  const el = (tag, attrs = {}, ...kids) => {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === "class") n.className = v; else if (k === "text") n.textContent = v;
      else if (k.startsWith("on")) n.addEventListener(k.slice(2), v); else n.setAttribute(k, v);
    }
    for (const c of kids) if (c != null) n.append(c);
    return n;
  };

  // ------------------------------------------------------------------ kana / accent (mirrors backend)
  const SMALL = new Set("ゃゅょぁぃぅぇぉゎャュョァィゥェォヮ");
  const SPECIAL = new Set(["ー", "っ", "ん", "ッ", "ン"]);
  function splitMorae(s) {
    const out = [];
    for (const ch of s) {
      if (SMALL.has(ch) && out.length && !SPECIAL.has(out[out.length - 1])) out[out.length - 1] += ch;
      else out.push(ch);
    }
    return out;
  }
  function hlPattern(n, accent, particles = 0) {
    const p = [];
    for (let i = 1; i <= n; i++) {
      if (accent === 1) p.push(i === 1 ? "H" : "L");
      else if (i === 1) p.push("L");
      else if (accent === 0 || i <= accent) p.push("H");
      else p.push("L");
    }
    for (let i = 0; i < particles; i++) p.push(accent === 0 ? "H" : "L");
    return p;
  }
  function accentType(n, a) { return a === 0 ? "heiban" : a === 1 ? "atamadaka" : a >= n ? "odaka" : "nakadaka"; }

  // ---- rōmaji (modified Hepburn with macrons: obāsan, bīru, kōkō, kitte, matcha)
  const ROMA = (() => {
    const m = {};
    const rows = {
      "": "あいうえお", k: "かきくけこ", g: "がぎぐげご", s: "さしすせそ", z: "ざじずぜぞ", t: "たちつてと",
      d: "だぢづでど", n: "なにぬねの", h: "はひふへほ", b: "ばびぶべぼ", p: "ぱぴぷぺぽ", m: "まみむめも", r: "らりるれろ",
    };
    for (const [c, ks] of Object.entries(rows)) [...ks].forEach((k, i) => { m[k] = c + "aiueo"[i]; });
    Object.assign(m, {
      し: "shi", ち: "chi", つ: "tsu", ふ: "fu", じ: "ji", ぢ: "ji", づ: "zu",
      や: "ya", ゆ: "yu", よ: "yo", わ: "wa", ゐ: "i", ゑ: "e", を: "o", ゔ: "vu",
      ぁ: "a", ぃ: "i", ぅ: "u", ぇ: "e", ぉ: "o", ゃ: "ya", ゅ: "yu", ょ: "yo", ゎ: "wa",
    });
    const yoon = { き: "ky", に: "ny", ひ: "hy", み: "my", り: "ry", ぎ: "gy", び: "by", ぴ: "py", し: "sh", ち: "ch", じ: "j", ぢ: "j" };
    for (const [k, c] of Object.entries(yoon)) { m[k + "ゃ"] = c + "a"; m[k + "ゅ"] = c + "u"; m[k + "ょ"] = c + "o"; }
    Object.assign(m, { // loanword combinations
      てぃ: "ti", でぃ: "di", とぅ: "tu", どぅ: "du", ふぁ: "fa", ふぃ: "fi", ふぇ: "fe", ふぉ: "fo",
      うぃ: "wi", うぇ: "we", うぉ: "wo", しぇ: "she", じぇ: "je", ちぇ: "che", つぁ: "tsa",
      ゔぁ: "va", ゔぃ: "vi", ゔぇ: "ve", ゔぉ: "vo",
    });
    return m;
  })();
  const MACRON = { a: "ā", i: "ī", u: "ū", e: "ē", o: "ō" };
  const macronize = (s) => (MACRON[s.slice(-1)] ? s.slice(0, -1) + MACRON[s.slice(-1)] : s);
  function romaji(kana) {
    const morae = splitMorae(toHira(kana || ""));
    let out = "", gem = false, lastV = "";
    morae.forEach((mo, i) => {
      if (mo === "っ") { gem = true; return; }
      if (mo === "ー") { out = macronize(out); lastV = ""; return; }
      if (mo === "ん") {
        out += /^[aiueoy]/.test(ROMA[morae[i + 1]] || "") ? "n'" : "n"; lastV = ""; return;
      }
      let r = ROMA[mo] ?? mo;
      // long vowels written with kana: aa → ā, uu/ou → ū/ō, ee → ē, oo → ō (ii and ei stay)
      if (!gem && /^[aueo]$/.test(r) &&
          (r === lastV || (r === "u" && lastV === "o"))) {
        out = macronize(out); lastV = ""; return;
      }
      if (gem) { r = r.startsWith("ch") ? "t" + r : r[0] + r; gem = false; }
      out += r;
      lastV = /[aiueo]$/.test(r) ? r.slice(-1) : "";
    });
    return out;
  }
  // rōmaji for "word + particle", e.g. はし + が → "hashi ga"
  const romajiPhrase = (base, particle) => romaji(base) + (particle ? " " + romaji(particle) : "");
  // ---- /rōmaji
  function resolveParticle(particle, n, accent) {
    if (particle === "none") return "";
    if (!particle || particle === "auto") return accent === n && n >= 1 ? "が" : "";
    return particle;
  }

  function patternSVG(kana, pattern, particleCount, { w = 30, h = 54 } = {}) {
    const n = kana.length;
    const W = Math.max(n * w, w), H = h;
    const y = (p) => (p === "H" ? 8 : H - 24);
    const pts = pattern.map((p, i) => [i * w + w / 2, y(p)]);
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.setAttribute("width", W); svg.setAttribute("height", H);
    const line = document.createElementNS(ns, "polyline");
    line.setAttribute("points", pts.map((p) => p.join(",")).join(" ")); line.setAttribute("class", "pat-line");
    svg.append(line);
    pts.forEach(([x, yy], i) => {
      const isP = i >= n - particleCount;
      const c = document.createElementNS(ns, "circle");
      c.setAttribute("cx", x); c.setAttribute("cy", yy); c.setAttribute("r", 4.5);
      c.setAttribute("class", "pat-dot" + (isP ? " particle" : ""));
      svg.append(c);
      const tx = document.createElementNS(ns, "text");
      tx.setAttribute("x", x); tx.setAttribute("y", H - 4); tx.setAttribute("class", "pat-kana" + (isP ? " particle" : ""));
      tx.textContent = kana[i];
      svg.append(tx);
    });
    return svg;
  }

  function wordView(word, pairParticle) {
    const base = splitMorae(word.reading);
    const part = resolveParticle(pairParticle, base.length, word.accent);
    const pm = splitMorae(part);
    return { kana: [...base, ...pm], pattern: hlPattern(base.length, word.accent, pm.length), particle: part, n: base.length };
  }

  // ------------------------------------------------------------------ API
  const api = (path) => state.api.replace(/\/+$/, "") + path;
  async function getJSON(path) {
    const r = await fetch(api(path));
    if (!r.ok) throw new Error(`${r.status} ${await r.text()}`);
    return r.json();
  }
  function targetParams(tg, extra = {}) {
    const p = new URLSearchParams({ text: tg.text, ...extra });
    if (tg.accent !== null && tg.accent !== undefined) p.set("accent", tg.accent);
    if (tg.reading) p.set("reading", tg.reading);
    p.set("particle", tg.particle ?? "auto");
    return p;
  }

  async function checkHealth() {
    const pill = $("#statusPill");
    try {
      const h = await getJSON("/api/health");
      state.health = h;
      const asr = h.asr.status === "ready" ? t("asrReady") : h.asr.status === "loading" || h.asr.status === "not_loaded" ? t("asrLoading") : t("asrOff");
      pill.textContent = `${t("apiOk")} · ${h.voicevox.available ? t("vvOn") : t("vvOff")}`;
      pill.className = "pill pill-ok";
      pill.title = `ffmpeg: ${h.ffmpeg ? "ok" : "missing"} · ${asr}`;
      $("#serverInfo").textContent = `ffmpeg: ${h.ffmpeg ? "✓" : "✗"} · VOICEVOX: ${h.voicevox.available ? "✓ " + (h.voicevox.version || "") : "✗ (pyopenjtalk)"} · ${asr} (${h.asr.model})`;
      if (h.asr.status === "loading" || h.asr.status === "not_loaded") setTimeout(checkHealth, 4000);
      return true;
    } catch (e) {
      pill.textContent = t("apiDown"); pill.className = "pill pill-bad"; pill.title = state.api;
      $("#serverInfo").textContent = `${t("apiDown")}: ${state.api} — ${e.message}`;
      return false;
    }
  }

  // ------------------------------------------------------------------ rendering
  function applyI18n() {
    document.documentElement.lang = state.lang;
    document.querySelectorAll("[data-i18n]").forEach((n) => { n.textContent = t(n.dataset.i18n); });
    document.querySelectorAll("[data-lang]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.lang === state.lang)));
    document.title = t("appName");
    if (!window.isSecureContext) { const b = $("#secureBanner"); b.textContent = t("insecure"); b.hidden = false; }
    renderCategories(); renderPairs(); renderWordCards(); renderTarget();
    if (state.lastResult) renderResult(state.lastResult);
    checkHealth();
  }

  function renderCategories() {
    const nav = $("#categoryTabs"); nav.replaceChildren();
    if (!state.data) return;
    for (const c of state.data.categories) {
      nav.append(el("button", {
        class: "tab", role: "tab", type: "button", "aria-selected": String(state.category === c),
        text: c.title[state.lang] || c.title.en,
        onclick: () => { state.category = c; state.pair = c.pairs[0]; state.wordIdx = 0; selectWord(0); renderCategories(); renderPairs(); },
      }));
    }
    $("#categoryDesc").textContent = state.category ? (state.category.description[state.lang] || "") : "";
  }

  function renderPairs() {
    const ul = $("#pairList"); ul.replaceChildren();
    if (!state.category) return;
    for (const p of state.category.pairs) {
      const label = p.words.map((w) => w.surface).join(" / ");
      ul.append(el("li", {}, el("button", {
        type: "button", "aria-current": String(state.pair === p),
        onclick: () => { state.pair = p; selectWord(0); renderPairs(); },
      }, el("span", { class: "jp", lang: "ja", text: label }), el("span", { class: "muted small", lang: "ja", text: p.words[0].reading }))));
    }
  }

  function renderWordCards(heardAccent = null) {
    const box = $("#wordCards"); box.replaceChildren();
    if (!state.pair || state.target?.custom) return;
    state.pair.words.forEach((w, i) => {
      const v = wordView(w, state.pair.particle);
      const heard = heardAccent !== null && i !== state.wordIdx && w.accent === heardAccent && w.reading === state.pair.words[state.wordIdx].reading;
      box.append(el("button", {
        type: "button", class: "word-card" + (heard ? " heard" : ""), "aria-pressed": String(i === state.wordIdx),
        onclick: () => selectWord(i),
      },
      el("span", { class: "badge", text: `${t("types")[accentType(v.n, w.accent)]} [${w.accent}]` }),
      el("span", { class: "surface", lang: "ja", text: w.surface }),
      el("span", { class: "romaji", text: romajiPhrase(w.reading, v.particle) }),
      el("span", { class: "meaning", text: w.meaning[state.lang] || w.meaning.en }),
      patternSVG(v.kana, v.pattern, splitMorae(v.particle).length, { w: 24, h: 46 })));
    });
  }

  function selectWord(i) {
    state.wordIdx = i;
    const w = state.pair.words[i];
    state.target = { text: w.surface, accent: w.accent, reading: w.reading, particle: state.pair.particle || "auto", meaning: w.meaning };
    state.lastResult = null; $("#resultCard").hidden = true;
    renderWordCards(); renderTarget();
  }

  async function renderTarget() {
    const tg = state.target;
    if (!tg) return;
    let kana, pattern, pc, n, accent;
    if (tg.info) {
      kana = tg.info.morae.map((m) => toHira(m.kana)); pattern = tg.info.pattern;
      pc = tg.info.morae.filter((m) => m.particle).length; n = tg.info.word_morae; accent = tg.info.accent;
      tg.particleText = tg.info.particle || "";
    } else {
      const v = wordView({ reading: tg.reading, accent: tg.accent }, tg.particle);
      kana = v.kana; pattern = v.pattern; pc = splitMorae(v.particle).length; n = v.n; accent = tg.accent;
      tg.particleText = v.particle;
    }
    $("#targetText").textContent = tg.text + (tg.particleText || "");
    // Own words/phrases: rōmaji from the backend's word-split *spelling*
    // (sensei, tōkyō ni ikimasu); pair words: from their reading.
    const spelling = tg.info?.spelling?.length ? tg.info.spelling.map(toHira) : null;
    $("#targetRomaji").textContent = spelling
      ? spelling.map(romaji).join(" ")
      : romajiPhrase(kana.slice(0, kana.length - pc).join(""), tg.particleText);
    const sayKana = spelling ? spelling.join("") : kana.join("");
    const meaning = tg.meaning ? ` · ${tg.meaning[state.lang] || tg.meaning.en}` : "";
    $("#targetMeta").textContent = `${t("saySay")} ${sayKana} · ${t("types")[accentType(n, accent)]} [${accent}] · ${n} ${t("morae")}${meaning}`;
    $("#targetPattern").replaceChildren(patternSVG(kana, pattern, pc));
  }
  const toHira = (s) => s.replace(/[ァ-ヶ]/g, (c) => String.fromCharCode(c.charCodeAt(0) - 0x60));

  // ------------------------------------------------------------------ TTS
  async function listen(speed = 1.0) {
    const tg = state.target; if (!tg) return;
    const p = targetParams(tg, { speed: String(speed) });
    const key = p.toString();
    try {
      let entry = state.ttsCache.get(key);
      if (!entry) {
        const r = await fetch(api("/api/tts?" + key));
        if (!r.ok) throw new Error(`${r.status} ${await r.text()}`);
        entry = { url: URL.createObjectURL(await r.blob()), engine: r.headers.get("X-TTS-Engine") };
        state.ttsCache.set(key, entry);
      }
      $("#ttsEngine").textContent = `${t("engine")}: ${entry.engine || "?"}`;
      await new Audio(entry.url).play();
    } catch (e) { toast(t("requestFailed") + e.message); }
  }

  // ------------------------------------------------------------------ recording
  const WORKLET = `
    class Grab extends AudioWorkletProcessor {
      process(inputs) { const ch = inputs[0] && inputs[0][0]; if (ch) this.port.postMessage(ch.slice(0)); return true; }
    }
    registerProcessor('grab', Grab);`;

  async function startRecording() {
    if (!navigator.mediaDevices?.getUserMedia) { toast(t("insecure")); return; }
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, sampleRate: 16000, echoCancellation: true, noiseSuppression: true },
      });
    } catch (e) { toast(e.name === "NotAllowedError" ? t("micDenied") : t("micError") + e.message); return; }

    let mode = state.quality;
    let mime = "audio/webm;codecs=opus";
    if (mode === "opus" && !(window.MediaRecorder && MediaRecorder.isTypeSupported(mime))) {
      if (window.MediaRecorder && MediaRecorder.isTypeSupported("audio/mp4")) mime = "audio/mp4";
      else { mode = "wav"; toast(t("dataSaverFallback")); }
    }
    const rec = { stream, mode, mime, started: performance.now() };
    if (mode === "opus") {
      rec.chunks = [];
      rec.mr = new MediaRecorder(stream, { mimeType: mime, audioBitsPerSecond: 24000 });
      rec.mr.ondataavailable = (e) => e.data.size && rec.chunks.push(e.data);
      rec.done = new Promise((res) => { rec.mr.onstop = () => res(new Blob(rec.chunks, { type: mime.split(";")[0] })); });
      rec.mr.start();
    } else {
      const ctx = new (window.AudioContext || window.webkitAudioContext)();
      const src = ctx.createMediaStreamSource(stream);
      rec.ctx = ctx; rec.buf = []; rec.rate = ctx.sampleRate;
      if (ctx.audioWorklet) {
        const url = URL.createObjectURL(new Blob([WORKLET], { type: "application/javascript" }));
        await ctx.audioWorklet.addModule(url);
        const node = new AudioWorkletNode(ctx, "grab");
        node.port.onmessage = (e) => rec.buf.push(e.data);
        src.connect(node); rec.node = node;
      } else {
        const node = ctx.createScriptProcessor(4096, 1, 1);
        node.onaudioprocess = (e) => rec.buf.push(new Float32Array(e.inputBuffer.getChannelData(0)));
        src.connect(node); node.connect(ctx.destination); rec.node = node;
      }
    }
    state.recording = rec;
    setRecordUI("recording");
    rec.timer = setInterval(() => {
      const s = (performance.now() - rec.started) / 1000;
      $("#recTimer").textContent = s.toFixed(1) + " s";
      if (s >= 6) stopRecording();
    }, 100);
  }

  async function stopRecording() {
    const rec = state.recording; if (!rec) return;
    state.recording = null;
    clearInterval(rec.timer);
    let blob;
    if (rec.mode === "opus") {
      rec.mr.stop(); blob = await rec.done;
    } else {
      rec.node.disconnect(); await rec.ctx.close();
      blob = encodeWav(downsample(concat(rec.buf), rec.rate, 16000), 16000);
    }
    rec.stream.getTracks().forEach((tr) => tr.stop());
    await submit(blob);
  }

  function concat(chunks) {
    const n = chunks.reduce((a, c) => a + c.length, 0);
    const out = new Float32Array(n); let o = 0;
    for (const c of chunks) { out.set(c, o); o += c.length; }
    return out;
  }
  function downsample(x, from, to) {
    if (from === to) return x;
    const ratio = from / to, n = Math.floor(x.length / ratio), out = new Float32Array(n);
    for (let i = 0; i < n; i++) { // box-filter decimation (simple anti-aliasing)
      const a = Math.floor(i * ratio), b = Math.min(x.length, Math.floor((i + 1) * ratio));
      let s = 0; for (let j = a; j < b; j++) s += x[j];
      out[i] = s / Math.max(1, b - a);
    }
    return out;
  }
  function encodeWav(x, sr) {
    const buf = new ArrayBuffer(44 + x.length * 2), v = new DataView(buf);
    const w = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
    w(0, "RIFF"); v.setUint32(4, 36 + x.length * 2, true); w(8, "WAVE"); w(12, "fmt ");
    v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
    v.setUint32(24, sr, true); v.setUint32(28, sr * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
    w(36, "data"); v.setUint32(40, x.length * 2, true);
    for (let i = 0; i < x.length; i++) { const s = Math.max(-1, Math.min(1, x[i])); v.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true); }
    return new Blob([buf], { type: "audio/wav" });
  }

  function setRecordUI(mode) {
    const b = $("#recordBtn");
    b.classList.toggle("recording", mode === "recording");
    b.classList.toggle("busy", mode === "busy");
    b.disabled = mode === "busy";
    $("#recordLabel").textContent = mode === "recording" ? t("stop") : mode === "busy" ? t("scoring") : t("record");
    if (mode === "idle") $("#recTimer").textContent = "";
  }

  async function submit(blob) {
    setRecordUI("busy");
    if (state.lastBlobUrl) URL.revokeObjectURL(state.lastBlobUrl);
    state.lastBlobUrl = URL.createObjectURL(blob);
    const tg = state.target;
    const fd = new FormData();
    const ext = blob.type.includes("wav") ? "wav" : blob.type.includes("mp4") ? "m4a" : "webm";
    fd.append("audio", blob, `recording.${ext}`);
    fd.append("text", tg.text);
    if (tg.accent !== null && tg.accent !== undefined) fd.append("accent", String(tg.accent));
    if (tg.reading) fd.append("reading", tg.reading);
    fd.append("particle", tg.particle ?? "auto");
    fd.append("mode", "fast"); // pitch result now, kana check follows
    const seq = ++state.scoreSeq;
    const t0 = performance.now();
    const show = (res) => {
      if (seq !== state.scoreSeq) return; // a newer recording superseded this one
      res._uploadBytes = blob.size; res._uploadType = blob.type;
      res._clientMs = performance.now() - t0;
      state.lastResult = res;
      renderResult(res);
    };
    try {
      const r = await fetch(api("/api/score"), { method: "POST", body: fd });
      if (!r.ok) throw new Error(`${r.status} ${await r.text()}`);
      const first = await r.json();
      show(first);
      setRecordUI("idle"); // can record again while the kana check runs
      if (first.kana_pending && first.job) {
        for (let i = 0; i < 6; i++) { // each request waits up to 30 s server-side
          const f = await fetch(api(`/api/score/${first.job}?wait=30`));
          if (f.status === 202) continue;
          if (!f.ok) throw new Error(`${f.status} ${await f.text()}`);
          const final = await f.json();
          final.upload = first.upload;
          show(final);
          break;
        }
      }
    } catch (e) { if (seq === state.scoreSeq) toast(t("requestFailed") + e.message); }
    finally { if (seq === state.scoreSeq && !state.recording) setRecordUI("idle"); }
  }

  // ------------------------------------------------------------------ results
  function setMeter(id, vid, v) {
    $(id).value = v ?? 0; $(vid).textContent = v == null ? "–" : Math.round(v);
  }
  function renderResult(res) {
    $("#resultCard").hidden = false;
    const s = res.scores;
    const ov = s.overall;
    const ring = $("#scoreRing");
    ring.style.setProperty("--p", ov ?? 0);
    ring.style.setProperty("--c", ov == null ? "var(--muted)" : ov >= 80 ? "var(--good)" : ov >= 60 ? "var(--warn)" : "var(--bad)");
    $("#scoreValue").textContent = res.kana_pending ? "…" : ov == null ? "–" : Math.round(ov);
    ring.classList.toggle("pending", !!res.kana_pending);
    setMeter("#mPitch", "#vPitch", s.pitch); setMeter("#mKana", "#vKana", s.kana); setMeter("#mDur", "#vDur", s.duration);
    if (res.kana_pending) $("#vKana").textContent = "…";

    const heard = $("#heard"); heard.replaceChildren();
    if (res.kana_pending) {
      heard.append(el("span", { class: "muted", text: t("checkingKana") }));
    } else if (res.kana) {
      heard.append(el("span", { class: "muted", text: t("heard") + ": " }),
        el("span", { class: "jp", lang: "ja", text: res.kana.heard_text || "—" }),
        el("span", { class: "muted", lang: "ja", text: res.kana.heard_kana ? ` (${toHira(res.kana.heard_kana)} · ${romaji(res.kana.heard_kana)})` : "" }));
    }
    if (res.detected && res.detected.accent !== res.target.accent && res.detected.margin >= 8) {
      const same = state.pair && !state.target.custom
        ? state.pair.words.find((w) => w.accent === res.detected.accent && w.reading === state.target.reading) : null;
      heard.append(el("div", { class: "muted", text:
        `${t("soundedLike")} ${same ? same.surface + " · " : ""}${t("types")[res.detected.type]} [${res.detected.accent}] ${res.detected.pattern.join("")}` }));
      renderWordCards(res.detected.accent);
    } else {
      renderWordCards();
    }

    const fb = $("#feedback"); fb.replaceChildren();
    for (const f of res.feedback) fb.append(el("li", { class: f.severity, text: f[state.lang] || f.en }));

    const kb = (res._uploadBytes / 1024).toFixed(1);
    const tm = res.timings || {};
    const parts = [["decode", tm.decode], ["pitch", (tm.features || 0) + (tm.align || 0)], ["asr", tm.asr]]
      .filter(([, v]) => v != null).map(([k, v]) => `${k} ${v.toFixed(2)}`).join(" · ");
    $("#uploadInfo").textContent = `${t("uploaded")} ${kb} KB (${res._uploadType || "?"}) · ${parts} · ${(res._clientMs / 1000).toFixed(2)} s`;
    $("#uploadInfo").title = "server timings (s) · total round trip incl. network";
    drawChart(res);
  }

  function cssVar(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }

  function drawChart(res) {
    const cv = $("#pitchCanvas");
    const dpr = window.devicePixelRatio || 1;
    const W = cv.clientWidth, H = 220;
    cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
    const g = cv.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
    const morae = res.morae, n = res.target.morae.length;
    if (!n) return;
    const pad = { l: 34, r: 12, t: 22, b: 30 };
    const vals = [...res.target_levels, ...res.contour.map((p) => p[1]).filter((v) => v !== null)];
    let lo = Math.min(...vals) - 1.5, hi = Math.max(...vals) + 1.5;
    if (!isFinite(lo) || !isFinite(hi)) { lo = -5; hi = 5; }
    const X = (x) => pad.l + (x / n) * (W - pad.l - pad.r);
    const Y = (v) => pad.t + (1 - (v - lo) / (hi - lo)) * (H - pad.t - pad.b);
    const muted = cssVar("--muted"), border = cssVar("--border"), text = cssVar("--text");
    const good = cssVar("--good"), bad = cssVar("--bad"), target = cssVar("--target");

    // grid: mora columns + semitone lines
    g.lineWidth = 1; g.strokeStyle = border; g.fillStyle = muted; g.font = "11px system-ui, sans-serif";
    for (let i = 0; i <= n; i++) { g.beginPath(); g.moveTo(X(i), pad.t - 8); g.lineTo(X(i), H - pad.b); g.stroke(); }
    const step = hi - lo > 12 ? 4 : 2;
    g.textAlign = "right"; g.textBaseline = "middle";
    for (let v = Math.ceil(lo / step) * step; v <= hi; v += step) {
      g.globalAlpha = 0.5; g.beginPath(); g.moveTo(pad.l, Y(v)); g.lineTo(W - pad.r, Y(v)); g.stroke(); g.globalAlpha = 1;
      g.fillText(`${v > 0 ? "+" : ""}${v}`, pad.l - 6, Y(v));
    }
    g.save(); g.translate(10, (pad.t + H - pad.b) / 2); g.rotate(-Math.PI / 2); g.textAlign = "center"; g.fillText("st", 0, 0); g.restore();

    // kana labels + mora scores
    g.textAlign = "center"; g.textBaseline = "alphabetic";
    res.target.morae.forEach((m, i) => {
      g.fillStyle = m.particle ? muted : text; g.font = "15px system-ui, 'Hiragino Sans', 'Noto Sans JP', sans-serif";
      g.fillText(toHira(m.kana), X(i + 0.5), H - 9);
      const sc = morae[i]?.score;
      if (sc != null) {
        g.font = "bold 11px system-ui, sans-serif"; g.fillStyle = sc >= 60 ? good : bad;
        g.fillText(Math.round(sc), X(i + 0.5), pad.t - 9);
      }
    });

    // target (dashed)
    g.setLineDash([6, 5]); g.strokeStyle = target; g.lineWidth = 2; g.beginPath();
    res.target_levels.forEach((v, i) => {
      const x0 = X(i + 0.15), x1 = X(i + 0.85);
      if (i === 0) g.moveTo(x0, Y(v)); else g.lineTo(x0, Y(v));
      g.lineTo(x1, Y(v));
    });
    g.stroke(); g.setLineDash([]);

    // learner contour (solid, coloured per mora)
    g.lineWidth = 3; g.lineCap = "round"; g.lineJoin = "round";
    let prev = null;
    for (const [x, v] of res.contour) {
      if (v === null) { prev = null; continue; }
      const k = Math.min(n - 1, Math.floor(x));
      const sc = morae[k]?.score;
      const col = sc == null ? muted : sc >= 60 ? good : bad;
      if (prev && x - prev[0] < 0.6) {
        g.strokeStyle = col; g.beginPath(); g.moveTo(X(prev[0]), Y(prev[1])); g.lineTo(X(x), Y(v)); g.stroke();
      }
      prev = [x, v];
    }
  }

  // ------------------------------------------------------------------ toast
  let toastTimer;
  function toast(msg) {
    let n = $("#toast");
    if (!n) {
      n = el("div", { id: "toast", role: "status" });
      Object.assign(n.style, { position: "fixed", left: "50%", bottom: "1.2rem", transform: "translateX(-50%)", background: "var(--text)", color: "var(--bg)", padding: ".6rem 1rem", borderRadius: "10px", maxWidth: "min(92vw, 560px)", zIndex: 50, fontSize: ".9rem", boxShadow: "0 6px 24px rgba(0,0,0,.2)" });
      document.body.append(n);
    }
    n.textContent = msg; n.hidden = false;
    clearTimeout(toastTimer); toastTimer = setTimeout(() => { n.hidden = true; }, 5000);
  }

  // ------------------------------------------------------------------ custom word
  async function useCustom(ev) {
    ev.preventDefault();
    const text = $("#customText").value.trim(); if (!text) return;
    const acc = $("#customAccent").value;
    const tg = { text, accent: acc === "" ? null : Number(acc), reading: null, particle: "auto", custom: true };
    try {
      tg.info = await getJSON("/api/target?" + targetParams(tg).toString());
      const sel = $("#customAccent"), cur = sel.value;
      sel.replaceChildren(el("option", { value: "", text: t("auto") }));
      for (let a = 0; a <= tg.info.word_morae; a++) sel.append(el("option", { value: String(a), text: `${a} · ${t("types")[accentType(tg.info.word_morae, a)]}` }));
      sel.value = cur;
      state.target = tg; state.pair = null; state.lastResult = null; $("#resultCard").hidden = true;
      renderPairs(); renderWordCards(); renderTarget();
    } catch (e) { toast(t("requestFailed") + e.message); }
  }

  // ------------------------------------------------------------------ init
  async function loadData() {
    try {
      state.data = await getJSON("/api/pairs");
    } catch {
      try { state.data = await (await fetch("minimal_pairs.json")).json(); } catch { state.data = null; }
    }
    if (state.data) {
      state.category = state.data.categories[0];
      state.pair = state.category.pairs[0];
      selectWord(0);
    }
    applyI18n();
  }

  function init() {
    $("#apiUrl").value = state.api;
    document.querySelectorAll('input[name="quality"]').forEach((r) => {
      r.checked = r.value === state.quality;
      r.addEventListener("change", () => { state.quality = r.value; store.set("quality", r.value); });
    });
    document.querySelectorAll("[data-lang]").forEach((b) => b.addEventListener("click", () => { state.lang = b.dataset.lang; store.set("lang", state.lang); applyI18n(); }));
    $("#settingsBtn").addEventListener("click", () => {
      const s = $("#settings"); s.hidden = !s.hidden; $("#settingsBtn").setAttribute("aria-expanded", String(!s.hidden));
    });
    $("#apiSave").addEventListener("click", () => { state.api = $("#apiUrl").value.trim() || defaultApi(); store.set("api", state.api); state.ttsCache.clear(); loadData(); });
    $("#apiReset").addEventListener("click", () => { store.del("api"); state.api = defaultApi(); $("#apiUrl").value = state.api; state.ttsCache.clear(); loadData(); });
    $("#listenBtn").addEventListener("click", () => listen(1.0));
    $("#slowBtn").addEventListener("click", () => listen(0.75));
    $("#recordBtn").addEventListener("click", () => (state.recording ? stopRecording() : startRecording()));
    $("#playMine").addEventListener("click", () => state.lastBlobUrl && new Audio(state.lastBlobUrl).play());
    $("#customForm").addEventListener("submit", useCustom);
    window.addEventListener("resize", () => state.lastResult && drawChart(state.lastResult));
    document.addEventListener("keydown", (e) => {
      if (e.target.matches("input, select, textarea")) return;
      if (e.code === "Space") { e.preventDefault(); $("#recordBtn").click(); }
      else if (e.key === "l") listen(1.0);
    });
    loadData();
  }
  init();
})();
