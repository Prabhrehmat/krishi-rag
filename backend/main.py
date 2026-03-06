from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware

from ingest import create_vectorstore
from rag import generate_answer_and_context
from evaluation.llm_judge import evaluate_answer

import shutil


app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/upload")

async def upload(file: UploadFile = File(...)):

    path = f"temp_{file.filename}"

    with open(path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    create_vectorstore(path)

    return {"message": "PDF processed"}


@app.get("/ask")

def ask(query: str):

    answer, context = generate_answer_and_context(query)

    evaluation = evaluate_answer(query, context, answer)

    return {
        "answer": answer,
        "evaluation": evaluation
    }