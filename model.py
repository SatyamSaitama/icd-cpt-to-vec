import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm
import numpy as np

# ===============================
# Load Data
# ===============================
data = pd.read_csv("data/ICD10codes_cleaned.csv")
data.columns = ["code", "description"]
icd_codes = data.copy()
icd_codes['type'] = 'dx'
icd_codes
cpt_codes = pd.read_csv("data/cpt_HCPCS.csv")
cpt_codes.columns = ["code", "description"]
cpt_codes['type'] = 'px'
cpt_codes.head()
all_codes = pd.concat([icd_codes,cpt_codes])
all_codes.shape
all_codes[all_codes.code == 'G12.2']
# ===============================
# Load BioClinicalBERT
# ===============================
model_name = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)

# Use GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

print(f"Running on: {device}")

# ===============================
# Function for batched embeddings
# ===============================
def batch_get_embeddings(texts, batch_size=128):
    embeddings = []
    dataloader = DataLoader(texts, batch_size=batch_size, shuffle=False)

    for batch in tqdm(dataloader, desc="Embedding in batches"):
        inputs = tokenizer(
            list(batch),
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=128
        ).to(device)

        with torch.no_grad():
            outputs = model(**inputs)

        batch_embeds = outputs.last_hidden_state.mean(dim=1)
        embeddings.extend(batch_embeds.cpu().numpy().tolist())

    return embeddings

df = all_codes.copy()
# ===============================
# Run embedding
# ===============================
df["vector"] = batch_get_embeddings(df["description"].tolist(), batch_size=128)

# ===============================
# Save outputs to ChromaDB
# ===============================
import chromadb
from chromadb.config import Settings

client = chromadb.Client(Settings())
collection = client.create_collection(name="medical_codes")

for _, row in df.iterrows():
    collection.add(
        ids=[row["code"]],
        embeddings=[row["vector"]],
        metadatas=[{"description": row["description"], "type": row["type"]}]
    )

print("✅ Embeddings computed and saved to ChromaDB!")
print(df.head())