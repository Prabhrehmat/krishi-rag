import numpy as np
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# load embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# load vector store
db = FAISS.load_local(
    "faiss_index",
    embeddings,
    allow_dangerous_deserialization=True
)

retriever = db.as_retriever(search_kwargs={"k":3})


dataset = [

("alkaline soil crops", "wheat"),
("neutral soil crops", "rice"),
("nitrogen fertilizer", "urea"),
("phosphorus fertilizer", "dap"),
("potassium fertilizer", "potash"),
("organic carbon improvement", "compost"),
("soil fertility improvement", "fertilizer"),
("fertile soil crops", "maize")

]


precisions = []
recalls = []
ranks = []

print("\nRunning Retrieval Evaluation...\n")

for query, keyword in dataset:

    docs = retriever.invoke(query)

    retrieved = [doc.page_content.lower() for doc in docs]

    relevant = 0
    rank = None

    for i,text in enumerate(retrieved):

        if keyword in text:

            relevant += 1

            if rank is None:
                rank = i+1


    # Precision@k
    precision = relevant / len(retrieved)

    # Recall
    recall = 1 if relevant > 0 else 0

    precisions.append(precision)
    recalls.append(recall)

    # MRR
    if rank:
        ranks.append(1/rank)
    else:
        ranks.append(0)


precision_score = np.mean(precisions)
recall_score = np.mean(recalls)
mrr_score = np.mean(ranks)


print("==============================")
print("RETRIEVAL EVALUATION RESULTS")
print("==============================")

print("Precision:", round(precision_score,3))
print("Recall:", round(recall_score,3))
print("MRR:", round(mrr_score,3))