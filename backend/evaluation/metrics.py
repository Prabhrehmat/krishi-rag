import numpy as np


def compute_mrr(retrieved_docs, ground_truth_keyword):
    """
    Mean Reciprocal Rank
    """

    for rank, doc in enumerate(retrieved_docs, start=1):
        if ground_truth_keyword.lower() in doc.lower():
            return 1 / rank

    return 0


def context_overlap_score(answer, context):
    """
    Measures how much answer overlaps with retrieved context
    """

    answer_words = set(answer.lower().split())
    context_words = set(context.lower().split())

    overlap = answer_words.intersection(context_words)

    if len(answer_words) == 0:
        return 0

    return len(overlap) / len(answer_words)


def faithfulness_score(answer, context):
    """
    Faithfulness = % of answer grounded in context
    """

    answer_sentences = answer.split(".")
    grounded = 0

    for sentence in answer_sentences:
        if sentence.strip() and sentence.lower() in context.lower():
            grounded += 1

    if len(answer_sentences) == 0:
        return 0

    return grounded / len(answer_sentences)


def hallucination_score(answer, context):
    """
    Hallucination = 1 - faithfulness
    """

    faith = faithfulness_score(answer, context)
    return 1 - faith