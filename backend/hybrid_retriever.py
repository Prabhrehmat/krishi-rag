import pickle
import numpy as np
from rank_bm25 import BM25Okapi
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings


class HybridRetriever:

    def __init__(self):

        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        self.vectorstore = FAISS.load_local(
            "faiss_index",
            embeddings,
            allow_dangerous_deserialization=True
        )

        with open("bm25_texts.pkl", "rb") as f:
            self.texts = pickle.load(f)

        with open("parent_map.pkl", "rb") as f:
            self.parent_map = pickle.load(f)

        tokenized_corpus = [doc.split() for doc in self.texts]
        self.bm25 = BM25Okapi(tokenized_corpus)

    # 🔥 HYDE + RERANK METHOD
    def retrieve_with_hyde(self, query, llm, k=4):

        hyde_prompt = f"""
Write a detailed hypothetical answer to this agricultural question:

{query}
"""
        hypothetical_answer = llm(hyde_prompt)

        if not hypothetical_answer or hypothetical_answer.strip() == "":
            search_query = query
        else:
            search_query = hypothetical_answer

        return self.hybrid_rerank(search_query, k)

    # 🔥 TRUE HYBRID RERANK
    def hybrid_rerank(self, query, k=4):

        # ----- FAISS SEARCH -----
        faiss_results = self.vectorstore.similarity_search_with_score(query, k=len(self.texts))

        faiss_scores = {}
        for doc, score in faiss_results:
            faiss_scores[doc.page_content] = 1 / (1 + score)  # convert distance to similarity

        # ----- BM25 SEARCH -----
        tokenized_query = query.split()
        bm25_scores_raw = self.bm25.get_scores(tokenized_query)

        bm25_scores = {}
        for idx, score in enumerate(bm25_scores_raw):
            bm25_scores[self.texts[idx]] = score

        # ----- NORMALIZATION -----
        if bm25_scores:
            max_bm25 = max(bm25_scores.values())
            if max_bm25 != 0:
                for key in bm25_scores:
                    bm25_scores[key] /= max_bm25

        # ----- MERGE SCORES -----
        final_scores = {}

        for text in self.texts:

            faiss_score = faiss_scores.get(text, 0)
            bm25_score = bm25_scores.get(text, 0)

            # Weighted sum (you can tune weights)
            final_scores[text] = 0.6 * faiss_score + 0.4 * bm25_score

        # ----- SORT BY FINAL SCORE -----
        ranked_texts = sorted(
            final_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )

        top_children = [item[0] for item in ranked_texts[:k]]

        # ----- MAP CHILD TO PARENT -----
        full_contexts = []

        for parent_id, parent_text in self.parent_map.items():
            for child in top_children:
                if child in parent_text:
                    full_contexts.append(parent_text)

        unique_parents = list(set(full_contexts))

        print("🔎 Re-ranking Applied by Parent-Child FAISS + BM25 saved")
        print("Top Parents Retrieved:", len(unique_parents))

        return unique_parents