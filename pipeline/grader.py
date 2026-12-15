import re # to find YES or NO in the reply
import time # to wait between test calls, to avoid the groq rate limit
from pipeline.generate import ask_llm # same llm call as router and generate

def grade(question, chunks, web=False):
    text = "\n\n".join(f"[{i+1}] {c['text']}" for i, c in enumerate(chunks)) # number the chunks, so the llm can point at them
    if web: # web results: conflicting values are still answerable, generate reconciles them
        rule = ("YES if the results contain relevant information that can answer the question, "
                "even if different sources report different values or dates, and even if values "
                "are broken down by city or region for a country-level question. "
                "NO only if the results are off-topic or contain no relevant facts for the question.")
    else: # pdf chunks: strict, the exact answer must be written there
        rule = ("YES only if the exact answer to the question is written in the chunks below. "
                "On-topic is not enough - the number or name must be there. "
                "NO if the exact answer is not in any chunk.")
    prompt = f"""Answer with one word only: YES or NO.
{rule}

Question: {question}

Chunks:
{text}"""
    raw = ask_llm(prompt)
    match = re.search(r"\b(YES|NO)\b", raw, re.I) # find the first YES or NO, whatever else it wrote
    if not match:
        return True # if it cannot be read, generate as before - do not block a good answer
    return match.group(1).upper() == "YES"

if __name__ == "__main__":
    from pipeline.retrieve import retrieve # the real retriever, same chunks the app gets
    DOC_ID = "DOS_ASSIGNMENT2-ef1035" # upload DOS_ASSIGNMENT2.pdf first, copy its doc_id from the uvicorn terminal
    tests = [("How many sustainable development goals are there?", True), ("Which goal is about gender equality?", True), ("What does SDG 13 deal with?", True), ("What is Yash Raj Gupta's CGPA?", False), ("Who is the prime minister of India?", False)] # question, expected
    score = 0 # count of correct answers
    for question, expected in tests:
        chunks = retrieve(DOC_ID, question) # top 8, with look-alikes included
        print(f"chunks: {len(chunks)}") # how many chunks came back - up to 8
        for c in chunks:
            print("-", c["text"][:120]) # first 120 characters of each chunk
        got = grade(question, chunks) # one call only, after the print loop
        ok = got == expected
        score += ok
        print(f"{'PASS' if ok else 'FAIL'}: {question} -> {got}, expected {expected}")
        time.sleep(5) # wait, so groq does not rate-limit
    print(f"score: {score} / {len(tests)}")

    # web test: conflicting prices should still pass with web=True
    conflict_chunks = [
        {"text": "Petrol price today in New Delhi is Rs. 102.12 per litre."},
        {"text": "The average petrol price in New Delhi stands at 102.12 per litre today."},
        {"text": "Petrol price in Delhi is 97.77 per litre as of 10 December 2026."},
    ] # two sources agree, one disagrees - still answerable
    print("grade web conflict:", grade("what is the price of petrol in delhi today?", conflict_chunks, web=True)) # expect True
    time.sleep(5)

    # web test: city-wise prices should pass with web=True
    from pipeline.web_search import search_web
    from datetime import datetime
    q = "What is petrol price in India?"
    today = datetime.now().strftime("%B %d, %Y")
    web_chunks = search_web(f"{q} {today}", max_results=10)
    for c in web_chunks:
        print(c["title"], "|", c["text"][:120]) # what search returned
    print("grade strict:", grade(q, web_chunks)) # old behaviour
    time.sleep(5)
    print("grade web:", grade(q, web_chunks, web=True)) # new behaviour