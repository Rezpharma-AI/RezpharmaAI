import sys, re

PATH = "api_server.py"
with open(PATH, "r", encoding="utf-8") as f:
    content = f.read()

had_crlf = "\r\n" in content
content = content.replace("\r\n", "\n")

# --- 1. Strengthen the system prompt ---
old_rule_3 = "3. Never invent drugs, interactions, probabilities, mechanisms, or numbers."
new_rule_3 = "3. Never invent, infer, extrapolate, or add clinical detail. Do not name specific tests, lab values, targets (e.g. INR, aPTT), timeframes, or thresholds unless they appear verbatim in the evidence."

if old_rule_3 in content:
    content = content.replace(old_rule_3, new_rule_3, 1)
    print("+ Rule 3 strengthened (no extrapolation)")
else:
    print("i Rule 3 already updated or not found")

old_rule_9 = '9. If the user asks "what should I do", give the recommended action verbatim.'
new_rule_9 = ('9. If the user asks "what should I do" or "what should I monitor", '
              'quote the recommended_action field verbatim. Do not add any monitoring method, '
              'lab, threshold, or frequency that is not in the evidence.')

if old_rule_9 in content:
    content = content.replace(old_rule_9, new_rule_9, 1)
    print("+ Rule 9 strengthened (verbatim action)")
else:
    print("i Rule 9 already updated or not found")

# Insert a new rule 12 about side-effect terminology
rule_11_marker = '11. If asked something outside the evidence, redirect to what the evidence does contain.'
rule_12 = rule_11_marker + '\n12. The KNOWLEDGE-BASE EXCERPTS section labeled "SIDE EFFECTS" contains the drug side-effect list. When the user asks about "side effects", "adverse reactions", or "ADRs", answer from that section — do NOT say the session has no evidence if that section is present.'

if rule_11_marker in content and "12. The KNOWLEDGE-BASE EXCERPTS section labeled" not in content:
    content = content.replace(rule_11_marker, rule_12, 1)
    print("+ Rule 12 added (side-effect terminology bridge)")

# --- 2. Rename the ADR section header in the evidence packet ---
old_header = 'lines.append("ADR associations (sample per drug):")'
new_header = 'lines.append("SIDE EFFECTS / ADR (sample per drug):")'

if old_header in content:
    content = content.replace(old_header, new_header, 1)
    print("+ ADR header renamed to 'SIDE EFFECTS / ADR'")
else:
    print("i ADR header already renamed or not found")

if had_crlf:
    content = content.replace("\n", "\r\n")
with open(PATH, "w", encoding="utf-8", newline="") as f:
    f.write(content)

print("Done. Run: python -m py_compile api_server.py")