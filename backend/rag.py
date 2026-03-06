from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from groq_llm import groq_generate


def generate_answer_and_context(question):

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = FAISS.load_local(
        "faiss_index",
        embeddings,
        allow_dangerous_deserialization=True
    )

    docs = vectorstore.similarity_search(question, k=4)

    context = "\n".join([d.page_content for d in docs])

    prompt = f"""
You are an expert soil scientist.

If the report is agriculture soil report → recommend crops and fertilizers.

If the report is geotechnical → explain soil for construction.

Context:
{context}

Question:
{question}

Answer clearly.
"""

    answer = groq_generate(prompt)

    return answer, context