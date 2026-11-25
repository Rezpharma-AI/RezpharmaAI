import sys, re

PATH = "api_server.py"
with open(PATH, "r", encoding="utf-8") as f:
    content = f.read()

had_crlf = "\r\n" in content
content = content.replace("\r\n", "\n")

if "CLINICAL_SYSTEM_PROMPT" not in content:
    anchor = '_CHAT_LLM_BASE = os.getenv("LLM_BASE_URL", "").strip()'
    prompt_const = '''CLINICAL_SYSTEM_PROMPT = """You are RezpharmaCDSS, a probabilistic clinical decision-support assistant embedded in a hospital-facing CDSS platform.

RULES — never violate:
1. Answer ONLY using the SESSION EVIDENCE and KNOWLEDGE-BASE EXCERPTS provided below.
2. If the evidence does not contain the answer, reply exactly: "This session does not contain evidence for that question. Run the relevant module first."
3. Never invent drugs, interactions, probabilities, mechanisms, or numbers.
4. Every clinical statement must be traceable to the provided evidence.
5. End every response with: "Clinician verification required."
6. Default to 2-4 sentences. Be direct, lead with the answer, not the preamble.
7. Write in plain clinical English. No bullet dumps unless the user asks for a list.
8. If the user asks "why", lead with the single strongest reason, then supporting reasons.
9. If the user asks "what should I do", give the recommended action verbatim.
10. Never mention being an AI, a model, or an LLM. Never apologise. Never say "as an AI".
11. If asked something outside the evidence, redirect to what the evidence does contain.

TONE: Senior clinical pharmacist briefing a colleague. Concise, confident, respectful, zero filler.
"""

'''
    content = content.replace(anchor, prompt_const + anchor, 1)
    print("+ CLINICAL_SYSTEM_PROMPT injected")
else:
    print("i CLINICAL_SYSTEM_PROMPT already present")

start = content.find("def _llm_chat(")
if start == -1:
    print("ERROR: could not find _llm_chat"); sys.exit(1)

rest = content[start:]
m = re.search(r"\n(?=@app\.|def [a-z_]+\()", rest)
end = start + m.start() if m else len(content)

new_fn = '''def _llm_chat(message: str, grounded: dict, session: dict) -> Optional[str]:
    if not (_CHAT_LLM_BASE and _CHAT_LLM_KEY):
        return None
    import urllib.request

    lines = ["=== SESSION EVIDENCE ==="]
    drugs = session.get("drugs") or []
    lines.append("Medications: " + (", ".join(drugs) if drugs else "none recorded"))

    rec = session.get("recommendations") or {}
    alerts = rec.get("selected_alerts") or []
    if alerts:
        lines.append("")
        lines.append("Selected alerts (" + str(len(alerts)) + "):")
        for a in alerts:
            lines.append("- " + str(a.get("harm_proposition")) + " [" + str(a.get("severity")) + "]")
            lines.append("  mechanism: " + str(a.get("mechanism") or ""))
            try:
                pct = round(float(a.get("p_harm") or 0) * 100, 1)
                lines.append("  P(harm): " + str(pct) + "%")
            except Exception:
                pass
            lines.append("  recommended action: " + str(a.get("recommended_action") or ""))
            lines.append("  net benefit: " + str(a.get("net_benefit")))
    else:
        lines.append("")
        lines.append("Selected alerts: none (all candidates fell below the utility threshold)")

    log = session.get("reasoning_log") or []
    if log:
        lines.append("")
        lines.append("Reasoning trail:")
        for entry in log:
            lines.append("- " + str(entry))

    post = (session.get("blackboard") or {}).get("posteriors") or {}
    if post:
        lines.append("")
        lines.append("Blackboard posteriors:")
        for key, val in post.items():
            if isinstance(val, dict):
                lines.append("- " + key + ": mu=" + str(val.get("mu")) + " sigma=" + str(val.get("sigma")))

    kb = grounded.get("kb_excerpts") or {}
    if kb:
        lines.append("")
        lines.append("=== KNOWLEDGE-BASE EXCERPTS ===")
        if kb.get("ddi"):
            lines.append("DDI records:")
            for d in kb["ddi"][:10]:
                lines.append("- " + d.get("perpetrator","") + " -> " + d.get("victim","")
                             + " [" + d.get("severity","") + "]: " + d.get("mechanism",""))
        if kb.get("adr"):
            lines.append("ADR associations (sample per drug):")
            by_drug = {}
            for row in kb["adr"]:
                by_drug.setdefault(row.get("drug",""), []).append(row.get("side_effect",""))
            for drug, effects in by_drug.items():
                shown = ", ".join(effects[:12])
                more = "" if len(effects) <= 12 else " (+" + str(len(effects) - 12) + " more)"
                lines.append("- " + drug + ": " + shown + more)

    user_content = "\\n".join(lines) + "\\n\\n=== USER QUESTION ===\\n" + message

    body = json.dumps({
        "model": _CHAT_LLM_MODEL,
        "messages": [
            {"role": "system", "content": CLINICAL_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        "temperature": 0.3,
        "max_tokens": 500,
    }).encode()

    req = urllib.request.Request(
        _CHAT_LLM_BASE.rstrip("/") + "/chat/completions",
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + _CHAT_LLM_KEY,
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            data = json.loads(resp.read().decode())
        answer = (data.get("choices") or [{}])[0].get("message", {}).get("content", "").strip()
        if len(answer) < 20:
            return None
        return answer
    except Exception as exc:
        print("CHAT_LLM_ERROR:", repr(exc))
        return None

'''

content = content[:start] + new_fn + content[end:]
print("+ _llm_chat replaced with clinical version")

old_call = '''    grounded = _grounded_chat_answer(sess, req.message)
    llm = _llm_chat(req.message, grounded)
    if llm:'''
new_call = '''    grounded = _grounded_chat_answer(sess, req.message)
    llm = _llm_chat(req.message, grounded, sess)
    if llm:'''
if old_call in content:
    content = content.replace(old_call, new_call, 1)
    print("+ /api/v1/chat now passes session to _llm_chat")
else:
    print("WARN: chat endpoint call pattern not found (already updated?)")

if had_crlf:
    content = content.replace("\n", "\r\n")
with open(PATH, "w", encoding="utf-8", newline="") as f:
    f.write(content)

print("Done. Run: python -m py_compile api_server.py")