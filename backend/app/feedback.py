"""Deterministic, rule-based EN/DE feedback derived from the acoustic and
ASR metrics. No language models involved."""

from __future__ import annotations

from .target import kata_to_hira

TYPE_NAMES = {
    "heiban": ("heiban (flat)", "Heiban (flach)"),
    "atamadaka": ("atamadaka (high start, then drop)", "Atamadaka (hoch am Anfang, dann Abfall)"),
    "nakadaka": ("nakadaka (drop in the middle)", "Nakadaka (Abfall in der Mitte)"),
    "odaka": ("odaka (drop after the word)", "Odaka (Abfall nach dem Wort)"),
}


def _h(k: str | None) -> str:
    return kata_to_hira(k or "")


def item(code: str, severity: str, en: str, de: str, mora: int | None = None) -> dict:
    return {"code": code, "severity": severity, "en": en, "de": de, "mora": mora}


def _pattern_str(p: list[str]) -> str:
    return "".join(p)


def build_feedback(*, audio: dict, target, morae: list, detected: dict | None,
                   kana: dict | None, scores: dict, final: bool = True) -> list[dict]:
    """`final=False` (kana check still running): no praise yet, since it
    would claim the kana are right before they were checked."""
    fb: list[dict] = []

    # ---- recording quality -------------------------------------------------
    if audio.get("no_speech"):
        fb.append(item("no_speech", "error",
                       "No speech detected. Move closer to the microphone and try again.",
                       "Keine Sprache erkannt. Geh näher ans Mikrofon und versuch es noch einmal."))
        return fb
    if audio.get("peak", 1.0) < 0.05:
        fb.append(item("too_quiet", "warn",
                       "The recording is very quiet — speak a little louder or move closer to the mic.",
                       "Die Aufnahme ist sehr leise — sprich etwas lauter oder geh näher ans Mikrofon."))
    if audio.get("clipped_ratio", 0.0) > 0.005:
        fb.append(item("clipping", "warn",
                       "The recording is distorted (clipping) — speak a bit softer or move back from the mic.",
                       "Die Aufnahme ist übersteuert — sprich etwas leiser oder geh weiter weg vom Mikrofon."))
    scored = [m for m in morae if m.score is not None]
    if len(scored) < max(1, (len(morae) + 1) // 2):
        fb.append(item("pitch_unclear", "warn",
                       "Pitch could only be measured on part of the word — speak clearly with a full voice (no whispering).",
                       "Die Tonhöhe war nur teilweise messbar — sprich deutlich mit voller Stimme (nicht flüstern)."))

    # ---- accent type -------------------------------------------------------
    t_type = target.accent_type
    if detected and detected.get("accent") is not None and detected["accent"] != target.accent and detected.get("margin", 0) >= 8:
        d_type = detected["type"]
        fb.append(item(
            "accent_mismatch", "error",
            f"Your pitch pattern sounded like {TYPE_NAMES[d_type][0]} "
            f"[{_pattern_str(detected['pattern'])}], but 「{target.text}」 is {TYPE_NAMES[t_type][0]} "
            f"[{_pattern_str(target.pattern)}].",
            f"Dein Tonhöhenverlauf klang wie {TYPE_NAMES[d_type][1]} "
            f"[{_pattern_str(detected['pattern'])}], aber 「{target.text}」 ist {TYPE_NAMES[t_type][1]} "
            f"[{_pattern_str(target.pattern)}]."))

    # ---- per-mora transitions (worst three) ------------------------------
    bad = sorted((m for m in morae if m.score is not None and m.score < 55 and m.transition), key=lambda m: m.score)
    prev_scored: dict[int, object] = {}
    last = None
    for m in morae:
        if m.score is not None:
            prev_scored[m.index] = last
            last = m
    for m in bad[:3]:
        p = prev_scored.get(m.index)
        pk, k, d = _h(p.kana if p else ""), _h(m.kana), m.delta or 0.0
        if m.transition == "fall":
            how_en = "it went up" if d > 0.5 else "it stayed level"
            how_de = "sie stieg an" if d > 0.5 else "sie blieb gleich"
            fb.append(item("missing_fall", "error",
                           f"Drop the pitch after 「{pk}」: 「{k}」 should be clearly lower ({how_en}, {d:+.1f} st).",
                           f"Senke die Tonhöhe nach 「{pk}」: 「{k}」 sollte deutlich tiefer sein ({how_de}, {d:+.1f} HT).",
                           m.index))
        elif m.transition == "rise":
            how_en = "it went down" if d < -0.5 else "it stayed level"
            how_de = "sie fiel ab" if d < -0.5 else "sie blieb gleich"
            fb.append(item("missing_rise", "error",
                           f"Rise from 「{pk}」 to 「{k}」: the second mora should be higher ({how_en}, {d:+.1f} st).",
                           f"Steige von 「{pk}」 zu 「{k}」 an: die zweite More sollte höher sein ({how_de}, {d:+.1f} HT).",
                           m.index))
        else:
            dir_en = "rose" if d > 0 else "dropped"
            dir_de = "stieg" if d > 0 else "fiel"
            fb.append(item("unexpected_change", "warn",
                           f"Keep 「{pk}」 and 「{k}」 at the same height — the pitch {dir_en} by {abs(d):.1f} semitones.",
                           f"Halte 「{pk}」 und 「{k}」 auf gleicher Höhe — die Tonhöhe {dir_de} um {abs(d):.1f} Halbtöne.",
                           m.index))

    # ---- kana / ASR --------------------------------------------------------
    asr_types = set()
    if kana:
        for e in kana["errors"][:4]:
            t, a, b, i = e["type"], _h(e.get("target")), _h(e.get("heard")), e.get("index")
            asr_types.add(t)
            prev = _h(target.morae[i - 1].kana) if i and 0 < i <= len(target.morae) else ""
            if t == "long_vowel_missing":
                fb.append(item(t, "error",
                               f"The long vowel after 「{prev}」 was too short — hold it for one full extra beat.",
                               f"Der lange Vokal nach 「{prev}」 war zu kurz — halte ihn einen ganzen Schlag länger.", i))
            elif t == "long_vowel_extra":
                fb.append(item(t, "error",
                               "You lengthened a vowel that should be short — keep every mora the same short length.",
                               "Du hast einen Vokal gedehnt, der kurz sein sollte — halte jede More gleich kurz.", i))
            elif t == "sokuon_missing":
                fb.append(item(t, "error",
                               "The small っ (double consonant) is missing — pause for one silent beat before the next consonant.",
                               "Das kleine っ (Doppelkonsonant) fehlt — mach vor dem nächsten Konsonanten eine stille Pause von einem Schlag.", i))
            elif t == "sokuon_extra":
                fb.append(item(t, "error",
                               "There is an extra pause (っ) that shouldn't be there — don't stop between the morae.",
                               "Da ist eine zusätzliche Pause (っ), die nicht hingehört — mach keinen Stopp zwischen den Moren.", i))
            elif t == "nasal":
                fb.append(item(t, "warn",
                               f"Check the 「ん」: heard 「{b or '–'}」 where 「{a or '–'}」 was expected. ん is a full mora of its own.",
                               f"Achte auf das 「ん」: gehört 「{b or '–'}」, erwartet 「{a or '–'}」. ん ist eine eigene volle More.", i))
            elif t == "particle_missing":
                fb.append(item(t, "warn",
                               "Say the particle が after the word — the accent drop is only audible on the following particle.",
                               "Sprich die Partikel が nach dem Wort — der Akzentabfall ist erst auf der folgenden Partikel hörbar.", i))
            else:
                fb.append(item(t, "error",
                               f"Heard 「{b or '–'}」 where 「{a or '–'}」 was expected.",
                               f"Gehört 「{b or '–'}」, erwartet 「{a or '–'}」.", i))

    # ---- acoustic duration --------------------------------------------------
    for m in morae:
        for iss in m.issues:
            if iss == "long_vowel_short" and "long_vowel_missing" not in asr_types:
                fb.append(item(iss, "warn",
                               f"The long vowel 「{_h(morae[m.index - 1].kana) if m.index else ''}ー」 sounded short — give 「ー」 a full beat.",
                               f"Der lange Vokal 「{_h(morae[m.index - 1].kana) if m.index else ''}ー」 klang kurz — gib 「ー」 einen ganzen Schlag.",
                               m.index))
            elif iss == "sokuon_short" and "sokuon_missing" not in asr_types:
                fb.append(item(iss, "warn",
                               "The っ pause was very short — hold the silence for a full beat.",
                               "Die っ-Pause war sehr kurz — halte die Stille einen vollen Schlag lang.", m.index))
            elif iss == "mora_too_long" and "long_vowel_extra" not in asr_types:
                fb.append(item(iss, "warn",
                               f"「{_h(m.kana)}」 was stretched — it should be one short beat.",
                               f"「{_h(m.kana)}」 war gedehnt — es sollte ein kurzer Schlag sein.", m.index))

    # ---- praise --------------------------------------------------------------
    ov = scores.get("overall")
    if final and ov is not None and not any(f["severity"] == "error" for f in fb):
        if ov >= 85:
            fb.append(item("great", "good",
                           f"Great! Pitch pattern {TYPE_NAMES[t_type][0]} [{_pattern_str(target.pattern)}] and kana sound right.",
                           f"Super! Akzentmuster {TYPE_NAMES[t_type][1]} [{_pattern_str(target.pattern)}] und Kana klingen richtig."))
        elif ov >= 65:
            fb.append(item("good", "good",
                           "Good — the overall pattern is right. Make the pitch steps a little clearer.",
                           "Gut — das Muster stimmt insgesamt. Mach die Tonhöhenschritte noch etwas deutlicher."))
    return fb
