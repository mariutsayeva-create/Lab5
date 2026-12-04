from pathlib import Path
from collections import Counter
import json
import math
import re
import pickle
import os
import numpy as np
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

DATA = json.loads(Path("results/chunks.json").read_text(encoding="utf-8"))

def tokenize(text):
    return re.findall(r"[а-яіїєґa-z0-9]+", text.lower())

# Створення TF-IDF-векторів
documents = [tokenize(item["text"]) for item in DATA]
vocabulary = sorted(set(word for doc in documents for word in doc))
idf = {
    word: math.log((len(documents) + 1) /
                   (sum(word in doc for doc in documents) + 1)) + 1
    for word in vocabulary
}

def vectorize(words):
    counts = Counter(words)
    vector = np.array([
        counts[word] * idf[word] for word in vocabulary
    ], dtype=float)
    norm = np.linalg.norm(vector)
    return vector / norm if norm else vector

vectors = np.array([vectorize(doc) for doc in documents])

with open("results/vector_store.pkl", "wb") as f:
    pickle.dump((vocabulary, idf, vectors, DATA), f)

print("Векторне сховище створено:", len(vectors), "векторів", flush=True)

def retrieve(question, top_k=2):
    query = vectorize(tokenize(question))
    scores = vectors @ query
    indices = np.argsort(scores)[::-1][:top_k]
    return [
        {
            "id": DATA[i]["id"],
            "source": DATA[i]["source"],
            "text": DATA[i]["text"],
            "score": float(scores[i])
        }
        for i in indices
    ]

api_key = os.getenv("GROQ_API_KEY")
client = Groq(api_key=api_key) if api_key else None

def generate_answer(question, found, use_rag=True):
    if use_rag:
        if not found or found[0]["score"] < 0.08:
            return "У базі документів недостатньо інформації для відповіді."
        context = "\n".join(x["text"] for x in found)
        prompt = f"""Відповідай українською, використовуючи лише контекст.
Не вигадуй фактів.

Контекст:
{context}

Запитання: {question}"""
    else:
        prompt = question

    if not client:
        return "Не знайдено GROQ_API_KEY у файлі .env"

    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {"role": "system", "content": "Ти навчальний асистент. Відповідай українською."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.2
    )
    return response.choices[0].message.content

questions = [
    "Що таке штучний інтелект?",
    "Що таке машинне навчання?",
    "Які існують типи машинного навчання?",
    "З яких шарів складається нейронна мережа?",
    "Де використовується обробка природної мови?"
]

report = []

for number, question in enumerate(questions, 1):
    print(f"\nОбробка запиту {number}/5...", flush=True)
    found = retrieve(question)
    answer = generate_answer(question, found)
    report.append({
        "number": number,
        "question": question,
        "found_chunks": found,
        "answer": answer
    })
    print("Запит:", question)
    print("Джерело:", found[0]["source"])
    print("Відповідь:", answer)

print("\nПеревірка запиту без відповіді в базі...", flush=True)
unknown = "Яка столиця Австралії?"
unknown_found = retrieve(unknown)
unknown_answer = generate_answer(unknown, unknown_found)
print("Запит:", unknown)
print("Відповідь:", unknown_answer)

print("\nПорівняння LLM без RAG та з RAG...", flush=True)
q = "Що таке нейронна мережа?"
found = retrieve(q)
without_rag = generate_answer(q, [], use_rag=False)
with_rag = generate_answer(q, found)

comparison = {
    "question": q,
    "without_rag": without_rag,
    "with_rag": with_rag
}

Path("results/test_results.json").write_text(
    json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
)
Path("results/comparison.json").write_text(
    json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8"
)

print("\nРезультати збережено у папці results.", flush=True)
