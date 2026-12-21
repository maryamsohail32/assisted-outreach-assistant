# Assisted Outreach Assistant v1

Terminal prototype for internship outreach. One user. The user pastes profile text, the system checks relevance, drafts a message with evidence-linked claims, blocks unsupported claims, and stores status in SQLite. The user edits, copies and sends manually.

This is not yet an "AI outreach assistant". The draft generator is a stub that only quotes profile sentences. The LLM support-check interface exists (`llm_check.py`) but has not been run against a real model yet: no API key is configured here.

## Honest scope
Included: pasted profile text, relevance draft/skip decision with reason, evidence claims with exact quotes, lexical support check, unlisted personal claim check, verified facts file, basic injection-pattern removal, synthetic evaluation set.

Not included: scraping, auto-send, LinkedIn login or password handling, multi-user accounts, Streamlit UI. Approval alone would not make automated scraping or sending compliant, so v1 keeps sending manual.

## Run
```bash
python3 outreach.py --name "Synthetic Person" --role "AI Lead" --company "Example Labs" --profile-file profile.txt
python3 evaluate.py
python3 -m pytest -q
```
Copy `verified_facts.example.json` to `verified_facts.json` and put only claims you can prove. The real `verified_facts.json` and the SQLite database are gitignored and must not be committed.

If pytest is unavailable, run the test functions with a small harness or install pytest in a virtual environment.

## How checks work
1. Draft generator interface returns a message plus claims. The stub needs no API key and only quotes relevant profile sentences.
2. Exact quote check verifies each quote exists in the pasted profile text. Its only job is catching fabricated quotes. It does not check whether the claim's meaning follows from the quote, so a low false-claim catch rate for this check alone is expected, not a failure. Meaning is the lexical check's job today, and the LLM check's job next.
3. Lexical support check measures word overlap between claim and quote. It is not semantic understanding: it cannot reliably tell "you lead the team" from "you joined the team", and negation such as "not" can slip through. It needs an LLM or NLI model to become a real support check.
4. Unlisted personal claim check flags personal assertions not backed by claims or verified facts.
5. Skill check only catches listed risky skills (kubernetes, pytorch, tensorflow, docker, production mlops, java, c++) not in `verified_facts.json` allowed list. Unlisted skills are not checked, this is a gap.
6. Profile text is treated as data. Sentences matching known instruction patterns are removed and flagged. This is a small, bypassable defense: reworded instructions can get past the patterns, and it has not been tested with an LLM yet.

## Evaluation
`data/synthetic_profiles.json` contains 48 synthetic profiles: relevant, low-info, irrelevant, mixed and prompt-injection cases. No real people data.

`data/claims_eval.json` (72 claims) is now the **development set**: it was inspected while fixing the checkers, so its numbers are not a final result. `data/claims_heldout_sealed.json` holds 36 new claims (18 false, 18 true) sealed for one final run after the LLM check is frozen. Do not tune prompts or checkers against it. Limitation: it is synthetic and same-author; ideally a classmate authors or replaces it before final reporting. SHA-256: `9805d0c94d31dfa7ef2a628d16e0927c01943b9481a73f16d60a18dfd6d3343e`.

`evaluate.py` reports decisions by label, and for each checker: how many deliberately false claim probes it caught, and how many correct claims it falsely blocked. False probes include changed numbers, reversed role (lead vs join), dropped negation, and a true quote with a wrong conclusion.

Limit: because the stub only quotes profile sentences, this evaluation does not measure draft quality. The stub has almost no chance to invent a false claim. The real test is on LLM-written drafts. Small synthetic sample only, no reply-rate claim.

## Schema
SQLite tables: `contacts`, `assessments`, `drafts`, `claims`, `events`. See `schema.sql`.

## Known checker gaps
- Relevance and injection term matching uses word boundaries (`has_term`), and `interns` is a relevant term. Injection pattern `act as` is word-boundary anchored.
- Lexical support includes a numbers-subset rule: every number in a claim must appear in its quote. Reversed role and negation are deliberately not regex-fixed; those failures stay visible in evaluation until an LLM/NLI check exists.
- Skill check only covers the listed risky skills above.

## Gaps and next step
LLM check interface is in `llm_check.py`: quote and claim are treated as data, malformed JSON or a failed call blocks the claim, and the comparison harness runs the LLM check 3 times per claim for consistency and reports model name, date and every wrong case for lexical, LLM and combined on the same set. It has not been run against a real model yet because no API key is configured in this environment, and no LLM numbers are claimed. Next step is not UI: freeze the prompt on the development set, then run once on the sealed held-out set and report that number, including any reversed-role or negation cases the LLM also misses.

Lexical and unlisted-claim checks are heuristics in v1. No UI yet, by design: checks first, Streamlit later.
