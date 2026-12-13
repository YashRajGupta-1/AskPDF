import json  # parse the llm reply
import re  # find the json part
import time  # wait between calls, to avoid the groq rate limit
from pipeline.generate import ask_llm  # reuse the same groq call as generate
from datetime import datetime  # today's date, for live questions

def route(question, doc_subject=""):
    today = datetime.now().strftime("%B %d, %Y")  # e.g. December 12, 2026
    prompt = f"""You classify a user message for a Corrective RAG agent. Reply with JSON only, no other text.
    Today's date: {today}
Keys:
- "route": must be either "CHAT" or "SEARCH".
- "rewritten": the question with ambiguous pronouns replaced using the document subject (if the subject is ambiguous or covers multiple people/topics, leave the question unchanged). Never add any date to it.
- "live": true ONLY if the question asks for current, live, or changing facts (prices, weather, scores, current leaders, recent news) and does not already mention a date or year. Otherwise false.

Rules:
1. Choose "CHAT" ONLY for greetings, casual chitchat, politeness ("hi", "thanks", "good morning"), basic math, or simple timeless general knowledge completely unrelated to the uploaded document ("what is the capital of France?", "explain photosynthesis in simple words").
2. Choose "SEARCH" for everything else: any question about the uploaded document or its subject, specific facts/entities, or live/current information (scores, prices, current leaders, weather, news). It will be checked against the document first and fall back to web search if needed.

Document subject: {doc_subject}
Examples:
"What is his CGPA?" (when subject is Yash Raj Gupta's resume) -> {{"route": "SEARCH", "rewritten": "What is Yash Raj Gupta's CGPA?", "live": false}}
"How many SDGs are there?" (when subject is SDGs) -> {{"route": "SEARCH", "rewritten": "How many SDGs are there?", "live": false}}
"Who is the prime minister of India?" -> {{"route": "SEARCH", "rewritten": "Who is the prime minister of India?", "live": true}}
"What is petrol price in India?" -> {{"route": "SEARCH", "rewritten": "What is petrol price in India?", "live": true}}
"Who invented the steam engine?" -> {{"route": "CHAT", "rewritten": "Who invented the steam engine?", "live": false}}
"What is the capital of France?" (when subject is SDGs) -> {{"route": "CHAT", "rewritten": "What is the capital of France?", "live": false}}
"Hi" -> {{"route": "CHAT", "rewritten": "Hi", "live": false}}
"what is 15 times 6?" -> {{"route": "CHAT", "rewritten": "what is 15 times 6?", "live": false}}

Question: {question}"""

    raw = ask_llm(prompt)  # one small llm call
    match = re.search(r"\{.*\}", raw, re.S)  # find the json part only
    if not match:  # no json found, safe default
        return {"route": "SEARCH", "rewritten": question, "live": False}
    try:
        data = json.loads(match.group(0))  # parse the json
    except Exception:  # bad json, safe default
        return {"route": "SEARCH", "rewritten": question, "live": False}

    r = str(data.get("route", "SEARCH")).upper().strip()  # clean the label
    if r not in ("CHAT", "SEARCH"):  # invalid label, safe default
        r = "SEARCH"
    rewritten = data.get("rewritten") or question  # keep the rewrite, or the original
    live = bool(data.get("live", False))  # date goes on the web query only
    return {"route": r, "rewritten": rewritten, "live": live}


if __name__ == "__main__":  # full test, run with python -m pipeline.router
    doc_subject = "Sustainable Development Goals (SDGs) and gender equality in education in India"
    tests = [
        ("what are its five themes?", "SEARCH"),
        ("how many sustainable development goals are there?", "SEARCH"),
        ("which goal is about gender equality?", "SEARCH"),
        ("which goal is about clean water and sanitation?", "SEARCH"),
        ("what does SDG 13 deal with?", "SEARCH"),
        ("name one scheme for girls' education mentioned in the document", "SEARCH"),
        ("what does the Right to Education Act guarantee?", "SEARCH"),
        ("what are the root causes of gender-based education disparity in India?", "SEARCH"),
        ("by which year should the SDGs be achieved?", "SEARCH"),
        ("what role does education play in tackling gender inequality in India?", "SEARCH"),
        ("what is the score of the india match today?", "SEARCH"),
        ("what is the petrol price in delhi today?", "SEARCH"),
        ("who is the current chief minister of uttar pradesh?", "SEARCH"),
        ("what is the temperature in mumbai right now?", "SEARCH"),
        ("is any new ipo launching this week?", "SEARCH"),
        ("who invented the steam engine?", "CHAT"),
        ("what was the petrol price in india in 2024?", "SEARCH"),
        ("hello, how are you?", "CHAT"),
        ("what is the difference between a list and a tuple?", "CHAT"),
        ("explain photosynthesis in simple words", "CHAT"),
        ("what is 15 times 6?", "CHAT"),
        ("good morning", "CHAT"),
    ]

    correct = 0  # count of right routes
    for q, expected in tests:  # run each question and compare
        result = route(q, doc_subject=doc_subject)  # full result, route plus rewritten plus live
        got = result["route"]  # only the route, for counting
        print(q, "->", got, "expected:", expected, "| live:", result["live"], "| rewritten:", result["rewritten"])  # show live and rewrite too
        if got == expected:  # add one when right
            correct += 1
        time.sleep(2)  # wait 2 seconds before the next call
    print("score:", correct, "/", len(tests))  # final count