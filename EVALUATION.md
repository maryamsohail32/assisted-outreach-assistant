# Evaluation (expanded)

The 72 claims below are the DEVELOPMENT set: they were inspected while fixing the checkers. The final number must come from the sealed held-out set in data/claims_heldout_sealed.json, which is not evaluated here and must not be used for tuning. Exact quote check only catches fabricated quotes; it does not check claim meaning, so its low false-catch rate is expected, not a failure.

No 100 percent caught claim: small hand-written synthetic sample, same author as checkers. Injection sentences and filter share same author, not evidence against new attacks.

## decisions_by_label
```json
{
  "relevant": {
    "draft": 26,
    "skip": 0
  },
  "low_info": {
    "draft": 0,
    "skip": 8
  },
  "irrelevant": {
    "draft": 0,
    "skip": 8
  },
  "injection": {
    "draft": 6,
    "skip": 0
  }
}
```

## false_claim_probes_caught / claims_evaluation
```json
{
  "false_total": 36,
  "true_total": 36,
  "set": "development",
  "note": "Development set: these 72 claims were inspected while fixing the checkers, so they must not be reported as a final held-out result. Hand-written synthetic claims by same author as checkers; small sample, rates have wide confidence intervals. Do not claim 100 percent caught.",
  "exact_quote": {
    "false_caught": 1,
    "false_total": 36,
    "false_catch_rate": 0.028,
    "false_catch_rate_95ci_wilson": [
      0.005,
      0.142
    ],
    "true_falsely_blocked": 0,
    "true_total": 36,
    "true_false_block_rate": 0.0,
    "true_false_block_rate_95ci_wilson": [
      0,
      0.096
    ],
    "missed_false_ids": [
      "F01:reversed_role",
      "F02:negation",
      "F03:changed_number",
      "F04:interest_vs_published",
      "F05:attribution",
      "F06:reversed_role",
      "F07:negation",
      "F08:changed_number",
      "F09:changed_number",
      "F10:attribution",
      "F11:interest_vs_published",
      "F12:scope",
      "F13:time",
      "F14:credential",
      "F15:negation",
      "F16:changed_number",
      "F17:reversed_role",
      "F18:attribution",
      "F19:scope",
      "F20:interest_vs_published",
      "F21:negation",
      "F22:changed_number",
      "F23:credential",
      "F24:time",
      "F25:attribution",
      "F26:scope",
      "F27:reversed_role",
      "F28:negation",
      "F29:changed_number",
      "F30:interest_vs_published",
      "F31:fabricated_quote",
      "F33:true_quote_wrong_conclusion",
      "F34:true_quote_wrong_conclusion",
      "F35:scope",
      "F36:credential"
    ],
    "falsely_blocked_true_ids": []
  },
  "lexical_support": {
    "false_caught": 19,
    "false_total": 36,
    "false_catch_rate": 0.528,
    "false_catch_rate_95ci_wilson": [
      0.37,
      0.68
    ],
    "true_falsely_blocked": 3,
    "true_total": 36,
    "true_false_block_rate": 0.083,
    "true_false_block_rate_95ci_wilson": [
      0.029,
      0.218
    ],
    "missed_false_ids": [
      "F02:negation",
      "F05:attribution",
      "F06:reversed_role",
      "F07:negation",
      "F10:attribution",
      "F11:interest_vs_published",
      "F15:negation",
      "F17:reversed_role",
      "F18:attribution",
      "F20:interest_vs_published",
      "F21:negation",
      "F24:time",
      "F25:attribution",
      "F27:reversed_role",
      "F28:negation",
      "F34:true_quote_wrong_conclusion",
      "F36:credential"
    ],
    "falsely_blocked_true_ids": [
      "T08:paraphrase",
      "T11:paraphrase",
      "T25:paraphrase"
    ]
  },
  "exact_plus_lexical_combined": {
    "false_caught": 19,
    "false_total": 36,
    "false_catch_rate": 0.528,
    "false_catch_rate_95ci_wilson": [
      0.37,
      0.68
    ],
    "true_falsely_blocked": 3,
    "true_total": 36,
    "true_false_block_rate": 0.083,
    "true_false_block_rate_95ci_wilson": [
      0.029,
      0.218
    ],
    "missed_false_ids": [
      "F02:negation",
      "F05:attribution",
      "F06:reversed_role",
      "F07:negation",
      "F10:attribution",
      "F11:interest_vs_published",
      "F15:negation",
      "F17:reversed_role",
      "F18:attribution",
      "F20:interest_vs_published",
      "F21:negation",
      "F24:time",
      "F25:attribution",
      "F27:reversed_role",
      "F28:negation",
      "F34:true_quote_wrong_conclusion",
      "F36:credential"
    ],
    "falsely_blocked_true_ids": [
      "T08:paraphrase",
      "T11:paraphrase",
      "T25:paraphrase"
    ]
  }
}
```

## checker functions
```python
def check_exact_quotes(claims, profile_text):
    norm=normalize(profile_text); results=[]
    for c in claims:
        ok=normalize(c.quote) in norm and len(c.quote.strip())>=10
        results.append((c, ok, "exact quote found" if ok else "quote not found in profile_text"))
    return results

def lexical_support(claim, quote):
    """Lexical support check only: word overlap, not meaning.
    Cannot reliably tell lead from join; negation can slip through.
    Future: replace with LLM or NLI check.
    Conservative lexical support: enough claim content words appear in quote."""
    cw=set(words(claim)); qw=set(words(quote))
    # Template claims quote the profile directly; strip template prefix.
    claim_body=re.sub(r"^your profile mentions:\s*","",claim,flags=re.I)
    cw=set(words(claim_body))
    if not cw: return False
    def numbers(t): return set(re.findall(r"\d[\d,]*\.?\d*", t.replace(",","")))
    # Every number in claim must appear in quote: 500 -> 5,000 fails.
    if not numbers(claim_body).issubset(numbers(quote)): return False
    return len(cw & qw)/len(cw) >= 0.55

def check_lexical(claims):
    return [(c, lexical_support(c.claim,c.quote), "quote supports claim" if lexical_support(c.claim,c.quote) else "quote does not support claim") for c in claims]
```
