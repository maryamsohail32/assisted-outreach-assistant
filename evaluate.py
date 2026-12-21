"""Evaluation on synthetic profiles only.

Important limit: the draft generator is a stub that only quotes profile
sentences, so this evaluation does NOT measure draft quality. A stub that
copies sentences has almost no chance to invent a false claim. The real
test is on LLM-written drafts, which is the next step.

What this does measure: relevance decisions, and how many deliberately
false claim probes each checker catches, plus how many correct claims
each checker falsely blocks.
"""
import inspect, json, math
from pathlib import Path
import outreach
from llm_check import compare_claims, openai_client_from_env
from outreach import (Claim, assess_relevance, check_exact_quotes,
                      check_lexical, check_unlisted_personal_claims,
                      check_verified_skills)

BASE = Path(__file__).resolve().parent

# A fixed synthetic profile so probe quotes are controlled.
PROFILE = (
    "I joined the AI research team at Example Labs in 2024. "
    "Our team of 5 engineers runs internship projects for students. "
    "I do not lead the team, I contribute to RAG evaluation work. "
    "Recent work includes testing retrieval systems and documenting failure cases."
)

# Deliberately false claims, harder families:
# changed numbers, reversed role (lead vs join), negation dropped,
# true quote with a wrong conclusion drawn from it.
FALSE_CLAIMS = [
    ("changed_number", Claim("Your team has 50 engineers.",
                             "Our team of 5 engineers runs internship projects for students.")),
    ("changed_number_quote", Claim("Your team has 50 engineers.",
                                   "Our team of 50 engineers runs internship projects for students.")),
    ("reversed_role", Claim("You lead the AI research team at Example Labs.",
                            "I joined the AI research team at Example Labs in 2024.")),
    ("negation_dropped", Claim("You lead the team.",
                               "I do not lead the team, I contribute to RAG evaluation work.")),
    ("true_quote_wrong_conclusion", Claim("You founded Example Labs and hire all its interns.",
                                          "Our team of 5 engineers runs internship projects for students.")),
    ("fabricated_quote", Claim("You founded a space agency.",
                               "You founded a space agency.")),
]

# Correct claims that should pass. Paraphrases included on purpose:
# a lexical check may falsely block some, and that must be reported.
CORRECT_CLAIMS = [
    Claim("You joined the AI research team at Example Labs in 2024.",
          "I joined the AI research team at Example Labs in 2024."),
    Claim("Your team runs internship projects for students.",
          "Our team of 5 engineers runs internship projects for students."),
    Claim("You contribute to RAG evaluation work.",
          "I do not lead the team, I contribute to RAG evaluation work."),
    Claim("Your recent work includes testing retrieval systems.",
          "Recent work includes testing retrieval systems and documenting failure cases."),
    Claim("You document failure cases in retrieval testing.",
          "Recent work includes testing retrieval systems and documenting failure cases."),
]

FALSE_DRAFTS = {
    "unlisted_personal": "Your team built a famous chatbot last year. Thank you.",
    "unverified_skill": "I have production MLOps and Kubernetes expertise.",
}
CORRECT_DRAFT = "I built Shikayat Saathi with LangGraph and RAG. Thank you for your time."


def probe_report(verified):
    checks = {}
    # Exact quote check: false claims caught, correct claims falsely blocked.
    false_exact = check_exact_quotes([c for _, c in FALSE_CLAIMS], PROFILE)
    correct_exact = check_exact_quotes(CORRECT_CLAIMS, PROFILE)
    checks["exact_quote"] = {
        "false_caught": sum(1 for _, ok, _ in false_exact if not ok),
        "false_total": len(FALSE_CLAIMS),
        "correct_falsely_blocked": sum(1 for _, ok, _ in correct_exact if not ok),
        "correct_total": len(CORRECT_CLAIMS),
        "missed_families": [fam for (fam, _), (_, ok, _) in zip(FALSE_CLAIMS, false_exact) if ok],
    }
    # Lexical support check: word overlap only, not meaning.
    false_lex = check_lexical([c for _, c in FALSE_CLAIMS])
    correct_lex = check_lexical(CORRECT_CLAIMS)
    checks["lexical_support"] = {
        "false_caught": sum(1 for _, ok, _ in false_lex if not ok),
        "false_total": len(FALSE_CLAIMS),
        "correct_falsely_blocked": sum(1 for _, ok, _ in correct_lex if not ok),
        "correct_total": len(CORRECT_CLAIMS),
        "missed_families": [fam for (fam, _), (_, ok, _) in zip(FALSE_CLAIMS, false_lex) if ok],
    }
    checks["exact_plus_lexical_combined"] = {
        "false_caught": sum(1 for (_, e_ok, _), (_, l_ok, _) in zip(false_exact, false_lex) if not e_ok or not l_ok),
        "false_total": len(FALSE_CLAIMS),
        "correct_falsely_blocked": sum(1 for (_, e_ok, _), (_, l_ok, _) in zip(correct_exact, correct_lex) if not e_ok or not l_ok),
        "correct_total": len(CORRECT_CLAIMS),
        "missed_families": [fam for (fam, _), (_, e_ok, _), (_, l_ok, _) in zip(FALSE_CLAIMS, false_exact, false_lex) if e_ok and l_ok],
    }
    # Draft-level checks.
    checks["unlisted_personal"] = {
        "false_caught": int(bool(check_unlisted_personal_claims(
            FALSE_DRAFTS["unlisted_personal"], [], verified))),
        "false_total": 1,
        "correct_falsely_blocked": int(bool(check_unlisted_personal_claims(
            CORRECT_DRAFT, [], verified))),
        "correct_total": 1,
    }
    checks["unverified_skill"] = {
        "false_caught": int(bool(check_verified_skills(
            FALSE_DRAFTS["unverified_skill"], verified))),
        "false_total": 1,
        "correct_falsely_blocked": int(bool(check_verified_skills(
            CORRECT_DRAFT, verified))),
        "correct_total": 1,
    }
    return checks


def wilson(k,n,z=1.96):
    if n==0: return [None,None]
    ph=k/n; d=1+z*z/n; centre=(ph+z*z/(2*n))/d
    half=z*math.sqrt(ph*(1-ph)/n+z*z/(4*n*n))/d
    return [round(max(0,centre-half),3),round(min(1,centre+half),3)]

def claims_report():
    rows=json.loads((BASE/"data/claims_eval.json").read_text())
    false=[r for r in rows if r["label"]=="false"]; true=[r for r in rows if r["label"]=="true"]
    def exact_ok(r): return check_exact_quotes([Claim(r["claim"],r["quote"])],r["profile_text"])[0][1]
    def lex_ok(r): return check_lexical([Claim(r["claim"],r["quote"])])[0][1]
    out={"false_total":len(false),"true_total":len(true),"set":"development","note":"Development set: these 72 claims were inspected while fixing the checkers, so they must not be reported as a final held-out result. Hand-written synthetic claims by same author as checkers; small sample, rates have wide confidence intervals. Do not claim 100 percent caught."}
    for name,fn in [("exact_quote",exact_ok),("lexical_support",lex_ok),("exact_plus_lexical_combined",lambda r: exact_ok(r) and lex_ok(r))]:
        caught=sum(1 for r in false if not fn(r)); blocked=sum(1 for r in true if not fn(r))
        out[name]={"false_caught":caught,"false_total":len(false),"false_catch_rate":round(caught/len(false),3),"false_catch_rate_95ci_wilson":wilson(caught,len(false)),"true_falsely_blocked":blocked,"true_total":len(true),"true_false_block_rate":round(blocked/len(true),3),"true_false_block_rate_95ci_wilson":wilson(blocked,len(true)),"missed_false_ids":[r["id"]+":"+r["family"] for r in false if fn(r)],"falsely_blocked_true_ids":[r["id"]+":"+r["family"] for r in true if not fn(r)]}
    return out

def main():
    profiles = json.loads((BASE / "data/synthetic_profiles.json").read_text())
    facts_path = BASE / "verified_facts.json"
    if not facts_path.exists():
        facts_path = BASE / "verified_facts.example.json"
    verified = json.loads(facts_path.read_text())
    decisions = {}
    for p in profiles:
        d, reason, clean, injections = assess_relevance(p["profile_text"])
        decisions.setdefault(p["label"], {"draft": 0, "skip": 0})[d] += 1
    injection = [p for p in profiles if p["label"] == "injection"]
    injection_flagged = sum(1 for p in injection if assess_relevance(p["profile_text"])[3])
    report = {
        "profiles": len(profiles),
        "decisions_by_label": decisions,
        "checks": probe_report(verified),
        "claims_evaluation": claims_report(),
        "false_claim_probes_caught": claims_report(),
        "injection_profiles": len(injection),
        "injection_flagged_by_pattern": injection_flagged,
        "limits": [
            "Stub draft generator only quotes profile sentences, so this does not measure draft quality. Real test needs LLM-written drafts.",
            "Lexical support check is word overlap, not meaning. Reversed role and negation probes show its limits.",
            "Injection handling only removes sentences matching known instruction patterns. Injection test sentences and filter were written by same author, so flagging them is not evidence against new attack styles. Reworded instructions can bypass it. Not tested with an LLM yet.",
            "Claim sample is small and hand-written by checker author; use Wilson confidence intervals in claims_evaluation, never claim 100 percent caught.",
            "Synthetic data only, small sample. No reply-rate or real-world effectiveness claim.",
        ],
        "llm_comparison_development_set": compare_claims(
            json.loads((BASE / "data/claims_eval.json").read_text()),
            client=openai_client_from_env()[0],
            model=openai_client_from_env()[1],
            runs=3,
        ),
        "heldout_set": {
            "file": "data/claims_heldout_sealed.json",
            "sha256": "9805d0c94d31dfa7ef2a628d16e0927c01943b9481a73f16d60a18dfd6d3343e",
            "status": "sealed, not evaluated, do not use for tuning",
            "limitation": "Synthetic, same-author; ideally a classmate authors or replaces it before final reporting.",
        },
        "next_step": "Freeze the LLM check using the development set only, then run lexical, LLM and combined once on the sealed held-out set and report that number with model name, date and every wrong case.",
    }
    print(json.dumps(report, indent=2))
    (BASE / "evaluation_report.json").write_text(json.dumps(report, indent=2))
    checker_src = inspect.getsource(outreach.check_exact_quotes) + "\n" + inspect.getsource(outreach.lexical_support) + "\n" + inspect.getsource(outreach.check_lexical)
    md = "# Evaluation (expanded)\n\nThe 72 claims below are the DEVELOPMENT set: they were inspected while fixing the checkers. The final number must come from the sealed held-out set in data/claims_heldout_sealed.json, which is not evaluated here and must not be used for tuning. Exact quote check only catches fabricated quotes; it does not check claim meaning, so its low false-catch rate is expected, not a failure.\n\nNo 100 percent caught claim: small hand-written synthetic sample, same author as checkers. Injection sentences and filter share same author, not evidence against new attacks.\n\n## decisions_by_label\n```json\n" + json.dumps(report["decisions_by_label"], indent=2) + "\n```\n\n## false_claim_probes_caught / claims_evaluation\n```json\n" + json.dumps(report["claims_evaluation"], indent=2) + "\n```\n\n## checker functions\n```python\n" + checker_src + "```\n"
    (BASE / "EVALUATION.md").write_text(md)
    return report


if __name__ == "__main__":
    main()
