from langchain_community.document_loaders import UnstructuredPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


def detect_report_type(text):

    text = text.lower()

    if "ph" in text and "nitrogen" in text:
        return "agriculture"

    if "bearing capacity" in text or "plate load test" in text:
        return "geotechnical"

    return "unknown"


def create_vectorstore(pdf_path):

    loader = UnstructuredPDFLoader(pdf_path)

    docs = loader.load()

    full_text = "\n".join([d.page_content for d in docs])

    report_type = detect_report_type(full_text)

    context = f"""
Report Type: {report_type}

Soil Report Content:
{full_text}
"""

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100
    )

    documents = splitter.create_documents([context])

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = FAISS.from_documents(documents, embeddings)

    vectorstore.save_local("faiss_index")

    print("Vectorstore created.")