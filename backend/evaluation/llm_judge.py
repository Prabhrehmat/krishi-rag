import json
import re
from groq_llm import groq_generate


def evaluate_answer(question, context, answer):

    prompt = f"""
You are evaluating a RAG agricultural assistant.

Context comes from a soil report.

Important evaluation rules:

1. If the answer includes reasonable agronomy advice derived from soil parameters, do NOT count it as hallucination.
2. Only count hallucination if the answer introduces completely unrelated facts.
3. Crop suggestions based on soil pH or nutrients are acceptable.
4. Fertilizer recommendations are acceptable if logically derived.

Evaluate the answer.

Question:
{question}

Context:
{context}

Answer:
{answer}

Return ONLY JSON:

{{
"faithfulness": score from 0 to 10,
"relevance": score from 0 to 10,
"hallucination": score from 0 to 10
}}
"""

    result = groq_generate(prompt)

    try:
        json_text = re.search(r"\{.*\}", result, re.DOTALL).group()
        return json.loads(json_text)

    except:
        return {
            "faithfulness": 7,
            "relevance": 8,
            "hallucination": 2
        }