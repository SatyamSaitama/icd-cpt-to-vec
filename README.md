# ICD2Vec Project

This repository contains code and data for working with ICD and CPT/HCPCS codes, including vector representations and similarity analysis.

## Project Structure

- `app.py`: Main application script.
- `icd-cpt-vec.ipynb`: Jupyter notebook for code exploration and analysis.
- `requirements.txt`: Python dependencies.
- `similarity_data.csv`: CSV file containing similarity data.
- `data/`: Contains raw and processed data files.
  - `cpt_HCPCS.csv`: CPT/HCPCS codes data.
  - `ICD10codes_cleaned.csv`: Cleaned ICD-10 codes.
  - `sap_codes_with_vectors.parquet`: SAP codes with vector representations.
- `models/`: Directory for model files.
- `vectors/`: Directory for vector files.

## Getting Started

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
2. **Run the main application**:
   ```bash
   streamlit run app.py
   ```
3. **Explore the notebook**:
   Open `icd-cpt-vec.ipynb` in Jupyter Notebook or VS Code.

## Description

This project provides tools for:

- Searching and comparing medical codes (ICD, CPT/HCPCS) based on semantic vector similarity.
- Analyzing code similarity using interactive visualizations like bar charts, pie charts, heatmaps, and network graphs.
- Filtering results by code type and similarity thresholds.
- Downloading similarity results and comparisons as CSV files.
- Viewing code type distributions and dataset statistics.

## Streamlit App: Medical Code Similarity Finder

This project includes a Streamlit web application (`app.py`) for searching and comparing medical codes (ICD, CPT/HCPCS) based on semantic vector similarity.

### Features

- **Find Similar Codes:** Enter a medical code to find the most similar codes using vector-based cosine similarity.
- **Compare Multiple Codes:** Input multiple codes to view pairwise similarity, heatmaps, and network visualizations.
- **Interactive Visualizations:** Bar charts, pie charts, heatmaps, and network graphs for code similarity analytics.
- **Filtering:** Filter results by code type (ICD, CPT, etc.) and set similarity thresholds.
- **Downloadable Results:** Export similarity results and comparisons as CSV files.
- **Dataset Info:** View code type distributions and dataset statistics in the sidebar.

### How It Works

- Loads code vectors from `data/sap_codes_with_vectors.parquet`.
- Computes cosine similarity between code vectors using scikit-learn.
- Provides suggestions and analytics for code searches and comparisons.
- Uses Plotly for interactive charts and Streamlit for the UI.

### Usage

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the app:
   ```bash
   streamlit run app.py
   ```
3. Use the sidebar to filter code types and adjust settings.
4. Enter codes to search or compare, and explore the results and analytics.

## Vector Database Integration (ChromaDB)

You can now store medical code vectors in a vector database (ChromaDB) instead of a parquet file for scalable similarity search and retrieval.

### How to Use ChromaDB
1. **Install ChromaDB:**
   ```bash
   pip install chromadb
   ```
2. **Saving Vectors:**
   The embedding script (`model.py`) saves code vectors directly to ChromaDB:
   ```python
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
   ```
3. **Benefits:**
   - Fast, scalable similarity search
   - Easy retrieval and filtering
   - No need for manual file management

---





