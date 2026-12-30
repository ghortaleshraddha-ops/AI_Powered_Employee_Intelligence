"""Gemini assistant grounded in the retrieved HR passages."""
import os
from google import genai
from rag import retrieve

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")


def ask(question):
    passages = retrieve(question)
    context = "\n\n".join(f"[{source}] {text}" for source, text, _ in passages)
    if not os.getenv("GEMINI_API_KEY"):
        return "GEMINI_API_KEY is not set. Closest policy text:\n\n" + context
    prompt = ("You are an HR assistant. Answer only from the context. "
              "If the answer is not there, say you don't know.\n\n"
              f"Context:\n{context}\n\nQuestion: {question}")
    try:
        with genai.Client() as client:
            reply = client.models.generate_content(model=MODEL_NAME, contents=prompt)
            return reply.text or "Gemini returned no text."
    except Exception as error:  # quota, network or model errors
        return f"Gemini request failed: {error}\n\nClosest policy text:\n\n{context}"


if __name__ == "__main__":
    print(ask(input("HR question: ")))
