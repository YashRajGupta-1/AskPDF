import json  # parse the llm reply
import re  # find the json part
import time  # wait between calls, to avoid the groq rate limit
from pipeline.generate import ask_llm  # reuse the same groq call as generate
from datetime import datetime  # today's date, for live questions

LIVE_WORDS = re.compile(r"\b(today|right now|now|current|currently|latest|this week|this month)\b", re.I)  # words that force live
DATED = re.compile(r"\b(19|20)\d{2}\b|\b(january|february|march|april|may|june|july|august|september|october|november|december)\b", re.I)  # explicit date or year
META = re.compile(r"\b(which|what) (llm|model|ai model)\b|\b(who|what) are you\b|\byour (name|model|llm)\b|\bare you (chatgpt|gpt-?4|an ai|a human)\b|\bwhat can you do\b|\bhow do you work\b", re.I)  # questions about the assistant itself

def _force_live(question, live):
    if DATED.search(question):  # a named date or year means not live, whatever the llm said
        return False
    if LIVE_WORDS.search(question):  # today/current/latest means live, whatever the llm said
        return True
    return live  # no strong signal, trust the llm

def route(question, doc_subject=""):
    if META.search(question):  # assistant identity questions never search the document or web
        return {"route": "CHAT", "rewritten": question, "live": False}
    today = datetime.now().strftime("%B %d, %Y")  # e.g. December 12, 2026
    prompt = f"""You classify a user message for a Corrective RAG agent. Reply with JSON only, no other text.
    Today's date: {today}
Keys:
- "route": must be either "CHAT" or "SEARCH".
- "rewritten": the question with ambiguous pronouns replaced using the document subject (if the subject is ambiguous or covers multiple people/topics, leave the question unchanged). Never add any date to it.
- "live": true ONLY if the question asks for current, live, or changing facts (prices, weather, scores, current leaders, recent news) and does not already mention a date or year. Otherwise false.

Rules:
1. Choose "CHAT" ONLY for greetings, casual chitchat, politeness ("hi", "thanks", "good morning"), basic math, questions about the assistant itself (its model, name, identity, or capabilities), or simple timeless general knowledge completely unrelated to the uploaded document ("what is the capital of France?", "explain photosynthesis in simple words").
2. Choose "SEARCH" for everything else: any question about the uploaded document or its subject, specific facts/entities, or live/current information (scores, prices, current leaders, weather, news). It will be checked against the document first and fall back to web search if needed.

Document subject: {doc_subject}
Examples:
"What is his CGPA?" (when subject is Yash Raj Gupta's resume) -> {{"route": "SEARCH", "rewritten": "What is Yash Raj Gupta's CGPA?", "live": false}}
"How many SDGs are there?" (when subject is SDGs) -> {{"route": "SEARCH", "rewritten": "How many SDGs are there?", "live": false}}
"Who is the prime minister of India?" -> {{"route": "SEARCH", "rewritten": "Who is the prime minister of India?", "live": true}}
"What is petrol price in India?" -> {{"route": "SEARCH", "rewritten": "What is petrol price in India?", "live": true}}
"what is the price of petrol in delhi today?" -> {{"route": "SEARCH", "rewritten": "what is the price of petrol in delhi today?", "live": true}}
"Who invented the steam engine?" -> {{"route": "CHAT", "rewritten": "Who invented the steam engine?", "live": false}}
"What is the capital of France?" (when subject is SDGs) -> {{"route": "CHAT", "rewritten": "What is the capital of France?", "live": false}}
"Hi" -> {{"route": "CHAT", "rewritten": "Hi", "live": false}}
"what is 15 times 6?" -> {{"route": "CHAT", "rewritten": "what is 15 times 6?", "live": false}}
"which LLM am I talking to?" -> {{"route": "CHAT", "rewritten": "which LLM am I talking to?", "live": false}}
"what is your model?" -> {{"route": "CHAT", "rewritten": "what is your model?", "live": false}}

Question: {question}"""

    raw = ask_llm(prompt)  # one small llm call
    match = re.search(r"\{.*\}", raw, re.S)  # find the json part only
    if not match:  # no json found, safe default
        return {"route": "SEARCH", "rewritten": question, "live": _force_live(question, False)}
    try:
        data = json.loads(match.group(0))  # parse the json
    except Exception:  # bad json, safe default
        return {"route": "SEARCH", "rewritten": question, "live": _force_live(question, False)}

    r = str(data.get("route", "SEARCH")).upper().strip()  # clean the label
    if r not in ("CHAT", "SEARCH"):  # invalid label, safe default
        r = "SEARCH"
    rewritten = data.get("rewritten") or question  # keep the rewrite, or the original
    live = _force_live(question, bool(data.get("live", False)))  # code has the final say on live
    return {"route": r, "rewritten": rewritten, "live": live}


if __name__ == "__main__":  # full test, run with python -m pipeline.router
    doc_subject = "Sustainable Development Goals (SDGs) and gender equality in education in India"
    tests = [
        ("what are its five themes?", "SEARCH", False),
        ("how many sustainable development goals are there?", "SEARCH", False),
        ("which goal is about gender equality?", "SEARCH", False),
        ("which goal is about clean water and sanitation?", "SEARCH", False),
        ("what does SDG 13 deal with?", "SEARCH", False),
        ("name one scheme for girls' education mentioned in the document", "SEARCH", False),
        ("what does the Right to Education Act guarantee?", "SEARCH", False),
        ("what are the root causes of gender-based education disparity in India?", "SEARCH", False),
        ("by which year should the SDGs be achieved?", "SEARCH", False),
        ("what role does education play in tackling gender inequality in India?", "SEARCH", False),
        ("what is the score of the india match today?", "SEARCH", True),
        ("what is the petrol price in delhi today?", "SEARCH", True),
        ("who is the current chief minister of uttar pradesh?", "SEARCH", True),
        ("what is the temperature in mumbai right now?", "SEARCH", True),
        ("is any new ipo launching this week?", "SEARCH", True),
        ("who invented the steam engine?", "CHAT", False),
        ("what was the petrol price in india in 2024?", "SEARCH", False),
        ("hello, how are you?", "CHAT", False),
        ("what is the difference between a list and a tuple?", "CHAT", False),
        ("explain photosynthesis in simple words", "CHAT", False),
        ("what is 15 times 6?", "CHAT", False),
        ("good morning", "CHAT", False),
        ("which LLM am I talking to?", "CHAT", False),
        ("what is your model?", "CHAT", False),
        ("who are you?", "CHAT", False),
    ]

    correct = 0  # count of right routes and live flags
    for q, expected_route, expected_live in tests:  # run each question and compare
        result = route(q, doc_subject=doc_subject)  # full result, route plus rewritten plus live
        got_route = result["route"]  # only the route, for counting
        got_live = result["live"]  # only the live flag, for counting
        ok = got_route == expected_route and got_live == expected_live  # both must match
        print(q, "->", got_route, "expected:", expected_route, "| live:", got_live, "expected live:", expected_live, "| rewritten:", result["rewritten"])  # show everything
        if ok:  # add one when both are right
            correct += 1
        time.sleep(6)  # wait 6 seconds before the next call
    print("score:", correct, "/", len(tests))  # final count