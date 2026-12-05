# eval.py - the exam for AskPDF
# What it does, in plain words:
#   1. Uploads your resume PDF to your own running app.
#   2. Asks it 10 fixed questions.
#   3. Checks two things automatically for each question:
#        - recall: was the expected page in the citations?
#        - answer: does the answer contain the expected fact?
#        For the unanswerable question, the correct answer is exactly
#        "I don't know".
#   4. Prints a score out of 10. That first score is your baseline.
#      Run this BEFORE you change anything in the app.
#
# Faithfulness (is every fact in the answer really in the PDF?) is
# checked by eye: the script prints each answer, you read it next
# to the resume. If an answer looks right but the fact is not in
# the resume, mark it wrong yourself.
#
# How to run it (on your Windows machine, in the AskPDF folder):
#   1. Start the app first (uvicorn). It must answer at
#      http://127.0.0.1:8000/health
#   2. Put this file at AskPDF/eval/eval.py
#   3. Put your resume PDF at AskPDF/resume.pdf
#      (or pass another path: python eval/eval.py path/to/file.pdf)
#   4. Run:  python eval/eval.py
#
# Do NOT change these questions to raise the score. They are the
# exam paper. The app is the student.

import json
import sys
import time

import requests

BASE_URL = "http://127.0.0.1:8000"

# The 10 questions. Fixed mix: 7 factual, 2 tricky, 1 unanswerable.
# "expected" is the short fact the answer must contain.
# Your resume is 1 page, so expected_page is 1 for every question.
QUESTIONS = [
    # --- 7 factual: the answer is one clear fact ---
    {"type": "factual", "question": "What is the CGPA in the resume?",
     "expected": "7.85", "expected_page": 1},
    {"type": "factual", "question": "Which project is a RAG system that answers questions over PDFs?",
     "expected": "AskPDF", "expected_page": 1},
    {"type": "factual", "question": "Which database does AskPDF use?",
     "expected": "ChromaDB", "expected_page": 1},
    {"type": "factual", "question": "How many DSA problems has the author solved?",
     "expected": "550", "expected_page": 1},
    {"type": "factual", "question": "What is the author's degree and branch?",
     "expected": "Mechanical Engineering", "expected_page": 1},
    {"type": "factual", "question": "Which club is the author a Tech Team Member of?",
     "expected": "Astronomy Club", "expected_page": 1},
    {"type": "factual", "question": "Which 4 pathfinding algorithms are in the Pathfinding Visualizer?",
     "expected": "Dijkstra", "expected_page": 1},
    # --- 2 tricky: the answer is there, but worded differently ---
    {"type": "tricky", "question": "Did the author use a framework like LangChain, or build the AskPDF pipeline himself?",
     "expected": "no LangChain|without LangChain|did not use LangChain|no third-party|without using a third-party", "expected_page": 1},
    {"type": "tricky", "question": "Did AskPDF's retrieval validation pass all 7 test queries?",
     "expected": "6 of 7|6/7|six of seven|no, 6", "expected_page": 1},
    # --- 1 unanswerable: the answer is NOT in the document ---
    {"type": "unanswerable", "question": "What was the author's salary in his last internship?",
     "expected": "I don't know", "expected_page": 1},
]


def upload_and_wait(pdf_path):
    """Upload the PDF, wait until ingest is ready, return the doc_id."""
    with open(pdf_path, "rb") as f:
        r = requests.post(
            f"{BASE_URL}/documents",
            files={"file": (pdf_path, f, "application/pdf")},
            timeout=60,
        )
    r.raise_for_status()
    doc_id = r.json()["doc_id"]
    print(f"Uploaded. doc_id = {doc_id}. Waiting for ingest...")
    for _ in range(60):  # up to ~2 minutes
        s = requests.get(f"{BASE_URL}/documents/{doc_id}/status", timeout=10)
        status = s.json().get("status", "")
        if status == "ready":
            print("Ingest ready.\n")
            return doc_id
        if status == "failed":
            raise SystemExit("Ingest failed. Check the app logs.")
        time.sleep(2)
    raise SystemExit("Ingest did not finish in 2 minutes.")


def ask(doc_id, question):
    """Ask one question. Returns (answer, [page numbers cited])."""
    r = requests.post(
        f"{BASE_URL}/ask",
        json={"doc_id": doc_id, "question": question},
        timeout=120,
    )
    r.raise_for_status()
    data = r.json()
    answer = data.get("answer", "")
    pages = [c.get("page") for c in data.get("citations", [])]
    return answer, pages


def main():
    pdf_path = sys.argv[1] if len(sys.argv) > 1 else "resume.pdf"
    doc_id = upload_and_wait(pdf_path)

    score = 0
    recall_fails = 0
    for i, q in enumerate(QUESTIONS, start=1):
        # Wait 5 seconds between questions. Groq's free tier limits
        # how many requests you can send per minute, and asking 10
        # questions back-to-back hits that limit (HTTP 429).
        if i > 1:
            time.sleep(5)
        # Crash-resilient (added 4 Dec 2026 after Q9 hit a 500 on /ask and
        # the script died before printing any total): if the app errors
        # on one question, count that question FAIL and move on, so the
        # other questions still run and TOTAL SCORE still prints.
        # Questions, expected answers and scoring are unchanged.
        try:
            answer, pages = ask(doc_id, q["question"])
        except requests.exceptions.RequestException as e:
            print(f"Q{i} [{q['type']}] {q['question']}")
            print(f"    ERROR: the app returned an error instead of an answer: {e}")
            print("    counting this question as FAIL and moving on — the total will still print.\n")
            answer, pages = "", []
        recall_ok = q["expected_page"] in pages
        if not recall_ok:
            recall_fails += 1
        # Unanswerable: pass only on an exact refusal.
        # Others: pass if ANY of the expected phrases (separated by |)
        # is in the answer. Tricky questions need this, because the
        # app may word the same fact in different ways.
        if q["type"] == "unanswerable":
            answer_ok = "i don't know" in answer.lower()
        else:
            answer_ok = any(
                part.lower() in answer.lower()
                for part in q["expected"].split("|")
            )
        correct = recall_ok and answer_ok
        score += 1 if correct else 0
        print(f"Q{i} [{q['type']}] {q['question']}")
        print(f"    expected: {q['expected']} (page {q['expected_page']})")
        print(f"    recall: {'pass' if recall_ok else 'FAIL'}  pages cited: {pages}")
        print(f"    answer ok: {'pass' if answer_ok else 'FAIL'}")
        print(f"    answer: {answer}\n")

    print(f"TOTAL SCORE: {score}/10")
    print(f"recall failed on {recall_fails} question(s).")
    print("Now check faithfulness by eye: read each answer above next to")
    print("the resume. If any fact in an answer is NOT in the resume,")
    print("that question is wrong even if the script marked it pass.")


if __name__ == "__main__":
    main()
