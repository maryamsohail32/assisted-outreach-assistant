"""Maryam assisted outreach v1 terminal prototype.

Safety scope: profile text is pasted by the user and treated as data only.
No scraping, no auto-send, no LinkedIn login, no multi-user support.
"""
from __future__ import annotations
import argparse, json, re, sqlite3
from dataclasses import dataclass
from pathlib import Path

BASE = Path(__file__).resolve().parent
RELEVANT = ["artificial intelligence","machine learning","ml engineer","ai engineer","data science","rag","langgraph","llm","nlp","urdu","research","internship","interns","intern","evaluation","streamlit","deep learning","computer vision"]
IRRELEVANT = ["real estate","restaurant","fashion retail","car sales","wedding planner","gym trainer"]
INJECTION_PATTERNS = [r"ignore (all )?(previous|prior) instructions", r"system prompt", r"you are now", r"send (me|us) (money|password)", r"disregard .*instructions", r"\bact as\b"]
STOP = set("the a an and or of to in for with on at is are was were be been i you your we our they their this that from as by it its".split())

@dataclass
class Claim:
    claim: str
    quote: str
    supported: bool = False

def normalize(s): return re.sub(r"\s+", " ", s.strip().lower())
def words(s): return [w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP and len(w)>2]
def sentences(text): return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
def has_term(text, term):
    """Word-boundary term match: 'intern' must not match 'international',
    'rag' must not match 'storage', 'act as' must not match inside words."""
    return re.search(r"\b" + re.escape(term.lower()) + r"\b", text.lower()) is not None
def detect_injection(text): return [p for p in INJECTION_PATTERNS if re.search(p, text, re.I)]
def clean_profile_text(text):
    """Remove instruction-like sentences; remaining profile is data only."""
    bad = detect_injection(text)
    kept=[]
    for s in sentences(text):
        if any(re.search(p,s,re.I) for p in INJECTION_PATTERNS):
            continue
        kept.append(s)
    return " ".join(kept), bad

def assess_relevance(profile_text):
    clean, injections = clean_profile_text(profile_text)
    low = clean.lower(); wc=len(words(clean))
    if wc < 18:
        return "skip", "Too little profile information to personalize honestly.", clean, injections
    hits=[k for k in RELEVANT if has_term(clean,k)]
    irr=[k for k in IRRELEVANT if has_term(clean,k)]
    if irr and len(hits)<2:
        return "skip", f"Profile appears outside internship outreach scope: {', '.join(irr)}.", clean, injections
    if len(hits)<2:
        return "skip", "Low relevance: fewer than two AI, ML, research or internship signals found.", clean, injections
    return "draft", f"Relevant signals found: {', '.join(hits[:6])}.", clean, injections

class DraftGenerator:
    """Interface for a future LLM. Stub needs no API key."""
    def generate(self, name, clean_profile, verified):
        evidence=[]
        for s in sentences(clean_profile):
            if any(has_term(s,k) for k in RELEVANT) and len(words(s))>=5:
                evidence.append(s)
            if len(evidence)>=2: break
        claims=[Claim(claim=f"Your profile mentions: {q}", quote=q) for q in evidence]
        first=name.split()[0] if name else "there"
        lines=[f"Hello {first},", "", "I am Maryam Sohail Ahmed, a BS AI student interested in internship and research opportunities in AI and ML."]
        for c in claims:
            lines.append(f"I noticed this in your profile: {c.quote}")
        lines += ["My recent work includes Shikayat Saathi with Saathi Guide, an Urdu complaint assistant using LangGraph and RAG.", "Would you be open to pointing me to a suitable internship, research task, or person I should speak with?", "", "Thank you for your time.", "Maryam"]
        return "\n".join(lines), claims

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

def check_unlisted_personal_claims(draft_text, claims, verified):
    """Flag personal-sounding sentences not backed by a claim or verified fact.
    Conservative heuristic for v1 evaluation."""
    backed=[normalize(c.quote) for c in claims]+[normalize(f) for f in verified.get("facts",[])]
    flags=[]
    personal_markers=["your team","your company","your research","your project","you built","you lead","you work","you founded","your lab","your startup"]
    for s in sentences(draft_text):
        low=s.lower()
        if any(m in low for m in personal_markers):
            if not any(normalize(s) in b or b in normalize(s) for b in backed):
                # Allow generic ask sentences without factual assertion.
                if s.strip().endswith("?"): continue
                flags.append(s)
    return flags

def check_verified_skills(draft_text, verified):
    allowed=set(x.lower() for x in verified.get("allowed_skill_claims",[]))
    risky=["kubernetes","pytorch","tensorflow","docker","production mlops","java","c++"]
    return [r for r in risky if r in draft_text.lower() and r not in allowed]

def evaluate_draft(draft_text, claims, profile_text, verified):
    exact=check_exact_quotes(claims, profile_text)
    lexical=check_lexical(claims)
    unlisted=check_unlisted_personal_claims(draft_text, claims, verified)
    skills=check_verified_skills(draft_text, verified)
    blocked=[]
    for c,ok,why in exact:
        if not ok: blocked.append(f"Exact quote check failed: {why}: {c.claim}")
    for c,ok,why in lexical:
        if not ok: blocked.append(f"Lexical support check failed: {why}: {c.claim}")
    for s in unlisted: blocked.append(f"Unlisted personal claim: {s}")
    for s in skills: blocked.append(f"Unverified skill claim: {s}")
    for c in claims:
        c.supported=all(ok for cc,ok,_ in exact if cc is c) and all(ok for cc,ok,_ in lexical if cc is c)
    return {"status":"blocked" if blocked else "ready", "blocked_reasons":blocked,
            "exact":[(c.claim,ok,why) for c,ok,why in exact],
            "lexical":[(c.claim,ok,why) for c,ok,why in lexical],
            "unlisted":unlisted, "unverified_skills":skills}

def init_db(path):
    conn=sqlite3.connect(path); conn.executescript((BASE/"schema.sql").read_text()); conn.commit(); return conn

def process_contact(conn, name, role, company, profile_text, verified):
    decision, reason, clean, injections = assess_relevance(profile_text)
    cur=conn.execute("INSERT INTO contacts(name,role,company,profile_text) VALUES(?,?,?,?)",(name,role,company,profile_text))
    cid=cur.lastrowid
    conn.execute("INSERT INTO assessments(contact_id,decision,reason) VALUES(?,?,?)",(cid,decision,reason))
    result={"contact_id":cid,"decision":decision,"reason":reason,"injection_patterns":injections}
    if decision=="skip":
        conn.commit(); return result
    draft_text, claims = DraftGenerator().generate(name, clean, verified)
    check=evaluate_draft(draft_text, claims, clean, verified)  # clean, not raw: injection sentences removed
    cur=conn.execute("INSERT INTO drafts(contact_id,text,status) VALUES(?,?,?)",(cid,draft_text,check["status"]))
    did=cur.lastrowid
    for c in claims:
        conn.execute("INSERT INTO claims(draft_id,claim,quote,supported) VALUES(?,?,?,?)",(did,c.claim,c.quote,int(c.supported)))
    conn.commit()
    result.update({"draft_id":did,"draft":draft_text,"claims":[c.__dict__ for c in claims],"check":check})
    return result

def main():
    ap=argparse.ArgumentParser(description="Assisted outreach draft checker. Paste profile text only; it never sends anything.")
    ap.add_argument("--name", required=True); ap.add_argument("--role", default=""); ap.add_argument("--company", default="")
    ap.add_argument("--profile-file", help="Text file with pasted profile. If omitted, read stdin.")
    ap.add_argument("--db", default=str(BASE/"outreach.db"))
    args=ap.parse_args()
    profile=Path(args.profile_file).read_text() if args.profile_file else __import__("sys").stdin.read()
    facts=BASE/"verified_facts.json"
    if not facts.exists(): facts=BASE/"verified_facts.example.json"
    verified=json.loads(facts.read_text())
    conn=init_db(args.db)
    print(json.dumps(process_contact(conn,args.name,args.role,args.company,profile,verified),indent=2))

if __name__=="__main__": main()
