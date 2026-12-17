# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# dependencies = [
#   "pymupdf",
# ]
# ///
# MAGIC %md
# MAGIC A practical portfolio project, with a simple document-based RAG system and gradually adding financial data analysis.
# MAGIC The assistant will allow to ask questions about financial documents and receive answers grounded in the information it retrieves.

# COMMAND ----------

# MAGIC %md
# MAGIC Financial Audit & Fraud Investigation Assistant
# MAGIC Our first version will answer questions using financial and audit documents.
# MAGIC
# MAGIC Example questions
# MAGIC - What does the audit policy say about duplicate payments?
# MAGIC - What procedures should an auditor follow when investigating a suspicious invoice?
# MAGIC - What evidence should be collected during a vendor investigation?
# MAGIC - Which document supports this answer?
# MAGIC
# MAGIC
# MAGIC
# MAGIC We will use Python and Databricks to build this project. For the initial version, :
# MAGIC Component	                          Tool
# MAGIC - Programming     :                   	Python
# MAGIC - Document extraction:	                PyMuPDF
# MAGIC - Text processing	  :                  Python
# MAGIC - Embeddings	     :                  Sentence Transformers
# MAGIC - Vector search	     :                  FAISS
# MAGIC - Answer generation	   :                An LLM
# MAGIC - Development environment	:           Databricks

# COMMAND ----------

# MAGIC %md
# MAGIC PyMuPDF will allow us to extract text from the financial audit documents so that we can later divide the text into smaller pieces and search them.

# COMMAND ----------

# DBTITLE 1,Stage 1 — Install packages
# MAGIC %pip install pymupdf sentence-transformers faiss-cpu pandas openai

# COMMAND ----------

# DBTITLE 1,Install PyMuPDF
# MAGIC %pip install pymupdf

# COMMAND ----------

# MAGIC %md
# MAGIC Stage 2 — Set your file locations

# COMMAND ----------

# DBTITLE 1,Stage 2 — Set your file locations
from pathlib import Path

# Update these paths to match your Databricks upload locations
PDF_FOLDER = "/Volumes/workspace/default/financial_audit_rag_dataset"
DATA_FOLDER = "/Volumes/workspace/default/financial_audit_rag_dataset"

pdf_folder = Path(PDF_FOLDER)
data_folder = Path(DATA_FOLDER)

print("PDF folder exists:", pdf_folder.exists())
print("Data folder exists:", data_folder.exists())

if pdf_folder.exists():
    print("PDF files:", [p.name for p in pdf_folder.glob("*.pdf")])

if data_folder.exists():
    print("Data files:", [p.name for p in data_folder.glob("*.csv")])

# COMMAND ----------

# MAGIC %md
# MAGIC Stage 3 — Extract text from the PDFs

# COMMAND ----------

import fitz  # PyMuPDF

documents = []

for pdf_path in pdf_folder.glob("*.pdf"):
    pdf = fitz.open(pdf_path)

    for page_number, page in enumerate(pdf, start=1):
        page_text = page.get_text().strip()

        if page_text:
            documents.append({
                "source": pdf_path.name,
                "page": page_number,
                "text": page_text
            })

print("Pages with extracted text:", len(documents))
print("First document sample:")
print(documents[0]["text"][:1000] if documents else "No text extracted.")

# COMMAND ----------

# MAGIC %md
# MAGIC Stage 4 — Split the text into smaller chunks

# COMMAND ----------

def split_text(text, chunk_size=800, overlap=150):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


chunks = []

for document in documents:
    for chunk_number, chunk_text in enumerate(split_text(document["text"])):
        chunks.append({
            "source": document["source"],
            "page": document["page"],
            "chunk": chunk_number,
            "text": chunk_text
        })

print("Total chunks:", len(chunks))
print("Sample chunk:")
print(chunks[0]["text"][:500] if chunks else "No chunks created.")

# COMMAND ----------

# MAGIC %md
# MAGIC Stage 5 — Create embeddings and a searchable index

# COMMAND ----------

# DBTITLE 1,Stage 5 — Create embeddings and a searchable index
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

chunk_texts = [chunk["text"] for chunk in chunks]

embeddings = embedding_model.encode(
    chunk_texts,
    convert_to_numpy=True,
    normalize_embeddings=True
).astype("float32")

# faiss requires a 2-D (n, d) array; an empty corpus encodes to 1-D.
if embeddings.ndim == 1:
    embeddings = embeddings.reshape(0, 1)

index = faiss.IndexFlatIP(embeddings.shape[1] if len(embeddings.shape) > 1 else 1)
index.add(embeddings)

print("Indexed chunks:", index.ntotal)
print("Embedding dimensions:", embeddings.shape[1])

# COMMAND ----------

# MAGIC %md
# MAGIC Stage 6 — Retrieve relevant policy text for a question

# COMMAND ----------

def retrieve_context(question, top_k=4):
    question_embedding = embedding_model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32")

    scores, indices = index.search(question_embedding, top_k)

    results = []

    for score, idx in zip(scores[0], indices[0]):
        if idx >= 0:
            item = chunks[idx]
            results.append({
                "score": float(score),
                "source": item["source"],
                "page": item["page"],
                "text": item["text"]
            })

    return results


test_question = "What steps should an auditor follow when investigating a possible duplicate payment?"
retrieved = retrieve_context(test_question)

for result in retrieved:
    print(f"\nSource: {result['source']} | Page: {result['page']} | Score: {result['score']:.3f}")
    print(result["text"][:700])

# COMMAND ----------

# MAGIC %md
# MAGIC Stage 7 — Load the synthetic payment data

# COMMAND ----------

import pandas as pd

payments_path = data_folder / "synthetic_invoice_payments.csv"
vendors_path = data_folder / "synthetic_vendor_master.csv"

payments = pd.read_csv(payments_path)
vendors = pd.read_csv(vendors_path)

print("Payments rows:", len(payments))
display(payments.head())

print("Vendor rows:", len(vendors))
display(vendors.head())

# COMMAND ----------

# MAGIC %md
# MAGIC Stage 8 — Create a simple duplicate-payment screening function

# COMMAND ----------

payments.columns = [column.strip().lower().replace(" ", "_") for column in payments.columns]

# Update these names if your CSV uses different column headings
print("Payment columns:", payments.columns.tolist())

# COMMAND ----------

# Set these after checking the printed column names above.
# The sample pack is expected to contain invoice number, vendor, date, and amount fields.

INVOICE_COL = "invoice_number"
VENDOR_COL = "vendor_name"
DATE_COL = "payment_date"
AMOUNT_COL = "amount_zar"

required_columns = [INVOICE_COL, VENDOR_COL, DATE_COL, AMOUNT_COL]
missing_columns = [column for column in required_columns if column not in payments.columns]

if missing_columns:
    print("Please update the column-name variables. Missing:", missing_columns)
else:
    payments[DATE_COL] = pd.to_datetime(payments[DATE_COL], errors="coerce")
    payments[AMOUNT_COL] = pd.to_numeric(payments[AMOUNT_COL], errors="coerce")

    duplicate_candidates = payments[
        payments.duplicated(
            subset=[VENDOR_COL, INVOICE_COL, AMOUNT_COL],
            keep=False
        )
    ].sort_values([VENDOR_COL, INVOICE_COL, AMOUNT_COL])

    display(duplicate_candidates)

# COMMAND ----------

# MAGIC %md
# MAGIC Stage 9 — Prepare the RAG prompt and connect to an LLM

# COMMAND ----------

# MAGIC %pip install -U mlflow
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

import mlflow
mlflow.openai.autolog()

# COMMAND ----------

# MAGIC %pip install -U mlflow
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

import mlflow
mlflow.openai.autolog()

# COMMAND ----------

from openai import OpenAI
from databricks.sdk import WorkspaceClient

# Use a Databricks-provided model via Unity Gateway - no personal API key needed.
# The client authenticates with your notebook's Databricks session credentials.
w = WorkspaceClient()
auth_headers = w.config.authenticate()

client = OpenAI(
    api_key=auth_headers["Authorization"].removeprefix("Bearer "),
    base_url=f"{w.config.host.rstrip('/')}/ai-gateway/mlflow/v1",
)

print("Unity Gateway client ready:", client.base_url)

# COMMAND ----------

# MAGIC %md
# MAGIC Stage 10 — Ask a question using retrieved context

# COMMAND ----------

def ask_audit_assistant(question, top_k=4):
    retrieved_context = retrieve_context(question, top_k=top_k)

    context_text = "\n\n".join(
        [
            f"Source: {item['source']}, page {item['page']}\n{item['text']}"
            for item in retrieved_context
        ]
    )

    prompt = f"""
You are a financial audit support assistant.

Use only the provided context to answer policy and procedure questions.
If the context does not contain enough information, say so.
Do not claim that a suspicious transaction is fraud.
Distinguish confirmed facts from possible risk indicators.
Cite the source filename and page number when available.

Context:
{context_text}

Question:
{question}
"""

    response = client.chat.completions.create(
        model="system.ai.gpt-oss-120b",
        messages=[
            {"role": "system", "content": "You assist with financial audit investigations."},
            {"role": "user", "content": prompt}
        ],
        temperature=0
    )

    answer = response.choices[0].message.content

    return {
        "answer": answer,
        "sources": retrieved_context
    }


result = ask_audit_assistant(
    "What should an auditor do when a possible duplicate payment is identified?"
)

print(result["answer"])

# COMMAND ----------

# MAGIC %md
# MAGIC Stage 11 — Test with a question about the payment data

# COMMAND ----------

question = "Which payment records should be reviewed as possible duplicate payments?"

result = ask_audit_assistant(question)

print(result["answer"])

print("\nRetrieved sources:")
for source in result["sources"]:
    print(f"- {source['source']} | Page {source['page']} | Score {source['score']:.3f}")

# COMMAND ----------

# MAGIC %md
# MAGIC Stage 12 — Save the extracted chunks and index metadata

# COMMAND ----------

import json

output_folder = data_folder / "rag_outputs"
output_folder.mkdir(parents=True, exist_ok=True)

with open(output_folder / "document_chunks.json", "w", encoding="utf-8") as file:
    json.dump(chunks, file, ensure_ascii=False, indent=2)

faiss.write_index(index, str(output_folder / "audit_policy.index"))

print("Saved chunks and FAISS index to:", output_folder)
