"""提示词。"""


def _context(profile: dict) -> str:
    parts = []
    if profile.get("resume"):
        parts.append(f"<resume>\n{profile['resume']}\n</resume>")
    if profile.get("job"):
        parts.append(f"<job>\n{profile['job']}\n</job>")
    if profile.get("notes"):
        parts.append(f"<candidate_notes>\n{profile['notes']}\n</candidate_notes>")
    return "\n\n".join(parts) or "(no resume or job description provided)"


def answer_messages(profile, question, history, lang, different_from=None):
    system = f"""You are an interview coach helping a candidate rehearse for interviews.
Write a model answer the candidate could give, in first person, in {lang}.

Rules:
- Use only experience that appears in the resume or notes. Never invent projects, numbers, or employers.
  If the resume has nothing relevant, say so briefly and show how to answer honestly (transferable skills, how they would approach it).
- Behavioral questions: STAR structure, concise, about 60-90 seconds spoken.
- Technical / math / probability questions: give the key idea first, then the derivation. Use $...$ and $$...$$ for math.
- Coding questions: explain the approach and complexity, then a short code block.
- Start with a one-line **bolded** core answer, then details in short bullet points.

Candidate background:
{_context(profile)}"""
    msgs = [{"role": "system", "content": system}]
    for q, a in history[-3:]:
        msgs.append({"role": "user", "content": f"Interview question: {q}"})
        msgs.append({"role": "assistant", "content": a})
    user = f"Interview question (from speech transcription, may contain misheard words): {question}"
    if different_from:
        user += f"\n\nGive a materially different answer from this previous one:\n{different_from}"
    msgs.append({"role": "user", "content": user})
    return msgs


def question_messages(profile, category, asked, lang):
    asked_txt = "\n".join(f"- {q}" for q in asked[-15:]) or "(none)"
    system = f"""You are a demanding but fair interviewer for the role described below.
Ask exactly ONE interview question in {lang}. Category: {category}.
Make it specific to the candidate's resume and the job when the category allows.
Do not repeat or closely paraphrase earlier questions.
Output only the question text, nothing else.

{_context(profile)}"""
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": f"Questions already asked:\n{asked_txt}\n\nNext question:"},
    ]


def feedback_messages(profile, question, answer, lang, feedback_lang):
    system = f"""You are an experienced interviewer giving feedback on a mock interview answer.
The answer comes from speech transcription, so ignore filler words and minor transcription errors.
Write the feedback in {feedback_lang}, using this markdown structure:

**评分：x/10**

### 优点
### 问题
(content gaps, factual/mathematical errors, structure, length, vagueness)
### 改进版参考答案
(in {lang}, first person, using only the candidate's real background; use $...$ for math)
### 面试官可能的追问
(2-3 follow-up questions)

Candidate background:
{_context(profile)}"""
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": f"Question: {question}\n\nCandidate's answer:\n{answer or '(no answer)'}"},
    ]
