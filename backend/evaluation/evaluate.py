import json
from rag import load_qa
from hybrid_retriever import HybridRetriever
from evaluation.metrics import (
    compute_mrr,
    context_overlap_score,
    faithfulness_score,
    hallucination_score
)
from evaluation.llm_judge import judge_answer


# 🔹 Define evaluation dataset
test_data = [
    {
        "question": "What is the soil pH?",
        "ground_truth_keyword": "pH"
    },
    {
        "question": "Is Nitrogen low?",
        "ground_truth_keyword": "Nitrogen"
    },
    {
        "question": "Is this soil good for farming?",
        "ground_truth_keyword": "soil"
    }
]


def run_evaluation():

    print("\n🚀 STARTING RAG SYSTEM EVALUATION\n")

    qa = load_qa()
    retriever = HybridRetriever()

    total_mrr = 0
    total_overlap = 0
    total_faithfulness = 0
    total_hallucination = 0

    for item in test_data:

        print("\n==========================================")
        print("🔎 Question:", item["question"])

        # 🔹 Retrieval Phase
        retrieved_docs = retriever.hybrid_rerank(item["question"])
        context = "\n".join(retrieved_docs)

        print("📚 Retrieved Parents:", len(retrieved_docs))

        # 🔹 Generation Phase
        answer = qa(item["question"])

        print("\n🧠 Model Answer:\n", answer)

        # 🔹 Classical Metrics
        mrr = compute_mrr(retrieved_docs, item["ground_truth_keyword"])
        overlap = context_overlap_score(answer, context)
        faith = faithfulness_score(answer, context)
        hallucination = hallucination_score(answer, context)

        print("\n📊 Classical Metrics:")
        print("MRR:", mrr)
        print("Context Overlap:", overlap)
        print("Faithfulness:", faith)
        print("Hallucination:", hallucination)

        # 🔹 LLM-as-a-Judge
        print("\n🤖 LLM-as-a-Judge Evaluation...")
        judge_result = judge_answer(item["question"], context, answer)

        print("LLM Judge Output:\n", judge_result)

        # 🔹 Aggregate
        total_mrr += mrr
        total_overlap += overlap
        total_faithfulness += faith
        total_hallucination += hallucination

    n = len(test_data)

    print("\n==========================================")
    print("📈 FINAL AGGREGATED REPORT")
    print("Average MRR:", total_mrr / n)
    print("Average Context Overlap:", total_overlap / n)
    print("Average Faithfulness:", total_faithfulness / n)
    print("Average Hallucination:", total_hallucination / n)
    print("==========================================\n")


if __name__ == "__main__":
    run_evaluation()