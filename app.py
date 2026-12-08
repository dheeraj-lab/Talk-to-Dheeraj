import re

import gradio as gr
from sentence_transformers import SentenceTransformer, util
from transformers import pipeline

# ---------- Load data ----------
raw_text = open("dheeraj_knowledge.md", encoding="utf-8").read()
system_prompt = open("system_prompt.txt", encoding="utf-8").read()
chunks = [c.strip() for c in raw_text.split("\n\n") if c.strip()]

# ---------- Load models ----------
embedder = SentenceTransformer("all-MiniLM-L6-v2")
chunk_emb = embedder.encode(chunks)
llm = pipeline("text-generation", model="Qwen/Qwen2.5-0.5B-Instruct")

FALLBACK = (
    "I don't have that information. "
    "You can contact Dheeraj at dheeraj200324@gmail.com"
)


# ---------- Retrieval ----------
def retrieve(question, k=3, threshold=0.2):
    q_emb = embedder.encode(question)
    hits = util.semantic_search(q_emb, chunk_emb, top_k=k)[0]
    hits = [h for h in hits if h["score"] >= threshold]
    return [(round(h["score"], 3), chunks[h["corpus_id"]]) for h in hits]


def topic(text):
    # chunk starts with "Topic — text", so take the part before the dash
    return re.split(r"\s[—–-]\s", text, maxsplit=1)[0]


# ---------- Answer ----------
def ask(question):
    question = question.strip()[:500]  # simple limit on very long inputs
    if not question:
        return "Please type a question about Dheeraj."

    results = retrieve(question)
    if not results:
        return FALLBACK

    context = "\n\n".join(text for _, text in results)
    sources = ", ".join(dict.fromkeys(topic(text) for _, text in results))

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]
    out = llm(messages, max_new_tokens=150, do_sample=False)
    answer = out[0]["generated_text"][-1]["content"]
    return f"{answer}\n\n(Sources: {sources})"


# ---------- UI ----------
def chat(message, history):
    return ask(message)


demo = gr.ChatInterface(
    chat,
    title="Talk to Dheeraj",
    description="Ask about Dheeraj's skills, projects and availability.",
)

if __name__ == "__main__":
    demo.launch()