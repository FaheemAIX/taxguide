import os
import json
from pathlib import Path
import pymupdf4llm
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document

# Import our secure settings
from app.core.config import settings

class TaxMateIngestionService:
    """
    Enterprise ETL Pipeline for TaxMate.
    Handles Extraction (PDF to MD), Transformation (Chunking/Routing), and Loading (ChromaDB).
    """
    def __init__(self):
        print("Initializing TaxMate Ingestion Service...")
        
        # 1. Bulletproof Absolute Pathing
        # __file__ is app/services/ingestion_service.py
        # .parents[2] moves up to the 'backend' root directory
        self.backend_dir = Path(__file__).resolve().parents[2]
        
        # 2. Define strict directories
        self.pdf_dir = self.backend_dir / "data" / "raw"
        self.processed_dir = self.backend_dir / "data" / "processed"
        self.chroma_dir = self.backend_dir / "chroma_db"
        
        # Ensure directories exist
        self.pdf_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        
        # 3. Configure the massive chunk size to prevent orphaned footnotes
        self.chunk_size = 6000
        self.chunk_overlap = 1500
        
        # 4. Initialize embedding engine
        self.embedding_model = OpenAIEmbeddings(
            model="text-embedding-3-small",
            api_key=settings.OPENAI_API_KEY
        )

    def extract_markdown(self) -> list:
        """Phase 1: Read PDFs and convert to Markdown"""
        print(f"\n--- PHASE 1: EXTRACTION ---")
        pdf_files = list(self.pdf_dir.glob("*.pdf"))
        
        if not pdf_files:
            raise FileNotFoundError(f"No PDFs found in {self.pdf_dir}. Please add documents.")
            
        print(f"Found {len(pdf_files)} PDFs.")
        raw_documents = []
        
        for pdf_path in pdf_files:
            print(f"Parsing: {pdf_path.name}...")
            md_text = pymupdf4llm.to_markdown(str(pdf_path))
            raw_documents.append({
                "source": pdf_path.name,
                "text": md_text
            })
            
        # Optional: Save raw markdown as a checkpoint
        raw_out = self.processed_dir / "raw_markdown.json"
        with open(raw_out, "w", encoding="utf-8") as f:
            json.dump(raw_documents, f, indent=4)
            
        return raw_documents

    def chunk_documents(self, raw_documents: list) -> list:
        """Phase 2: Dynamic Routing and Structural Splitting"""
        print(f"\n--- PHASE 2: TRANSFORMATION (CHUNKING) ---")
        
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap
        )
        
        master_chunks = []
        
        for doc in raw_documents:
            source_name = doc["source"]
            markdown_content = doc["text"]
            print(f"Routing and splitting: {source_name}...")
            
            # The Dynamic Router
            if "Ordinanace" in source_name or "Ordinance" in source_name:
                headers_mapping = [("#", "Chapter"), ("##", "Part"), ("###", "Section_or_Division")]
            elif "Salient" in source_name:
                headers_mapping = [("#", "Legislative_Act"), ("##", "Measure_Type")]
            elif "Rate_Card" in source_name:
                headers_mapping = [("#", "TaxMate_Document"), ("##", "Tax_Slab_Category")]
            else:
                headers_mapping = [("#", "Header_1"), ("##", "Header_2")]

            # Step A: Structural Split
            md_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_mapping, strip_headers=False)
            structural_chunks = md_splitter.split_text(markdown_content)
            
            # Step B: Provenance Injection
            for chunk in structural_chunks:
                chunk.metadata["source"] = source_name
                
            # Step C: Safety Net Split (Massive chunks for full context)
            final_sized_chunks = text_splitter.split_documents(structural_chunks)
            master_chunks.extend(final_sized_chunks)
            
        print(f"Generated {len(master_chunks)} metadata-rich chunks.")
        return master_chunks

    def build_vector_db(self, chunks: list):
        """Phase 3: Embed and Persist to ChromaDB"""
        print(f"\n--- PHASE 3: LOADING TO CHROMADB ---")
        persist_dir_str = str(self.chroma_dir.resolve())
        print(f"Target Database Location: {persist_dir_str}")
        print("Connecting to OpenAI API... This may take a few minutes.")
        
        # This creates or overwrites the database with the new chunks
        vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=self.embedding_model,
            persist_directory=persist_dir_str,
            collection_name="taxmate_enterprise_v1"
        )
        
        print("SUCCESS: Vector database compiled and permanently saved!")

    def run_pipeline(self):
        """Executes the entire ETL pipeline."""
        print("Starting TaxMate ETL Pipeline...")
        raw_docs = self.extract_markdown()
        chunks = self.chunk_documents(raw_docs)
        self.build_vector_db(chunks)
        print("ETL Pipeline Complete.")

# This allows you to run the script directly from the terminal
if __name__ == "__main__":
    service = TaxMateIngestionService()
    service.run_pipeline()