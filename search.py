
import faiss
import json
import numpy as np

from sentence_transformers import SentenceTransformer, CrossEncoder


# STEP 1: Load models
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)


# STEP 2: Load FAISS index and chunks
index = faiss.read_index("faiss.index")

with open("chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)


# STEP 3: Search and rerank
def search_pdf(question, candidate_k=10, final_k=5):

    # Generate question embedding
    query_vector = embedding_model.encode(
        [question],
        normalize_embeddings=True
    )

    query_vector = np.array(
        query_vector,
        dtype="float32"
    )

    # Retrieve candidate chunks from FAISS
    candidate_k = min(candidate_k, index.ntotal)

    scores, indices = index.search(
        query_vector,
        candidate_k
    )

    candidates = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        candidates.append({
            "index": int(idx),
            "faiss_score": float(score),
            "text": chunks[idx]["text"]
        })

    if not candidates:
        print("No relevant chunks found.")
        return

    # Rerank candidates
    pairs = [
        [question, candidate["text"]]
        for candidate in candidates
    ]

    rerank_scores = reranker.predict(pairs)

    for candidate, rerank_score in zip(
        candidates, rerank_scores
    ):
        candidate["rerank_score"] = float(rerank_score)

    # Sort by reranker score (highest first)
    candidates.sort(
        key=lambda x: x["rerank_score"],
        reverse=True
    )

    # STEP 4: Relevance check

    best_score = candidates[0]["rerank_score"]

    second_score = (
        candidates[1]["rerank_score"]
        if len(candidates) > 1
        else float("-inf")
    )

    score_gap = best_score - second_score

    print("\n--- RELEVANCE CHECK ---")
    print("Best score:", round(best_score, 3))
    print("Score gap:", round(score_gap, 3))

    # Initial heuristic thresholds
    MIN_BEST_SCORE = -8
    MIN_SCORE_GAP = 2

    if best_score < MIN_BEST_SCORE and score_gap < MIN_SCORE_GAP:
        print("\nNo sufficiently relevant information found in the PDF.")
        return

    # STEP 5: Display final results
    print("\n--- RERANKED RESULTS ---")

    for candidate in candidates[:final_k]:

        idx = candidate["index"]
        chunk = chunks[idx]

        print("\nReranker score:",
              round(candidate["rerank_score"], 3))

        print("FAISS similarity:",
              round(candidate["faiss_score"], 3))

        print("Section:", chunk["section"])
        print("Page:", chunk["page"])
        print("Content:", chunk["text"])


# STEP 6: Ask questions
while True:

    question = input("\nAsk your PDF (exit to quit): ")

    if question.lower() == "exit":
        break

    search_pdf(question)
