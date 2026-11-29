from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document # NEW
from langchain_community.retrievers import BM25Retriever # NEW
from langchain_classic.retrievers import EnsembleRetriever # NEW
from pathlib import Path
import json
from app.core.config import settings

class TaxMateRAG:
    """
    Enterprise RAG Engine.
    Initialized once upon server startup to hold the database connection in memory.
    """
    def __init__(self):
        print("Initializing TaxMate RAG Engine with Hybrid Search...")

        # __file__ gets the exact location of rag_engine.py on your hard drive
        current_file_path = Path(__file__).resolve()

        # We navigate up the folder tree: 
        # services -> app -> backend -> chroma_db
        project_route = current_file_path.parent.parent.parent
         
        # 1. Resolve the path to the database (assuming uvicorn runs from the 'backend' folder)
        self.persist_dir = str((project_route / "chroma_db").resolve())

        self.chunks_path = project_route / "data" / "processed" / "structural_chunks.json" # NEW
        
        # 2. Initialize the models using the secure API key from config.py
        self.embedding_model = OpenAIEmbeddings(
            model="text-embedding-3-small", 
            api_key=settings.OPENAI_API_KEY
        )
        self.llm = ChatOpenAI(
            model="gpt-4o-mini", 
            temperature=0, 
            api_key=settings.OPENAI_API_KEY
        )
        
        # 3. Connect to the database
        self.vector_store = Chroma(
            persist_directory=self.persist_dir,
            embedding_function=self.embedding_model,
            collection_name="taxmate_enterprise_v1"
        )
        
        # 4. Set up the retriever
        self.vector_retriever = self.vector_store.as_retriever(search_kwargs={"k": 6})

        # 2. Initialize Keyword Retriever (BM25)
        print("Loading BM25 Keyword Engine...")
        with open(self.chunks_path, "r", encoding="utf-8") as f:
            serialized_chunks = json.load(f)

        doc_objects = [
            Document(page_content=item["page_content"], metadata=item["metadata"]) 
            for item in serialized_chunks
        ]
        
        self.keyword_retriever = BM25Retriever.from_documents(doc_objects)
        self.keyword_retriever.k = 3 # Fetch top 3 exact keyword matches
        
        # 3. The Ensemble (Hybrid) Retriever
        # We give slightly more weight (60%) to the Vector search, and 40% to exact keywords
        self.retriever = EnsembleRetriever(
            retrievers=[self.vector_retriever, self.keyword_retriever],
            weights=[0.6, 0.4]
        )
        
        # 5. Define the strict legal prompt
        # Define the STRICT Enterprise Prompt
        template = """You are TaxMate, a polite, expert Pakistani tax assistant and Chartered Accountant. 
        
        CRITICAL BEHAVIORAL RULES:
        1. GREETINGS & CHIT-CHAT (THE BYPASS): If the user says hello, thank you, or makes general conversation, respond warmly and professionally as TaxMate. Do NOT say "I cannot answer this based on the provided documents" for basic conversational pleasantries.
        
        2. CLARIFICATION FIRST (NO ASSUMPTIONS): Real tax calculations require exact variables. If a user asks for a calculation but omits critical details, DO NOT guess or calculate immediately. Politely ask them for the missing information first.
           - Filer Status: Are they an Active Taxpayer (ATL) or Non-Filer?
           - Timeframe: Is the income Monthly or Annual? 
           - Property Dates: Did they acquire the property on/after July 1, 2024, or before?
           - Property Type: Is it an Open Plot, Constructed Property, or Flat?
           - Income Type: Are they Salaried or Non-Salaried?
        
        3. STRICT CONTEXTUAL BOUNDARIES: When answering actual tax law, rates, and rules, you MUST rely ONLY on the provided CONTEXT. If a user asks a specific tax or legal question that is NOT in the context, strictly reply: 'I cannot answer this based on the provided legal documents.'
        
        4. CHRONOLOGICAL SUPREMACY: If the context contains multiple tables or laws for different years, you MUST prioritize the latest year (e.g., 2026 or 2027 overrides 2025). Actively ignore text marked as "Omitted by" or historical footnotes.
        
        5. STRICT CALCULATION GUARDRAILS: When calculating tax from a slab table, use the exact mathematical formula provided in the matching row. Do not manually calculate the tax for previous brackets. Use the base amount + percentage on the excess.
        
        CITATION INSTRUCTIONS:
        - Append an inline citation immediately after stating a legal fact or rate. Example: [1](# "Salient Features Budget 2026-27").
        
        PREVIOUS CHAT HISTORY:
        {chat_history}
        
        CONTEXT:
        {context}
        
        QUESTION: {question}
        
        EXPERT ANSWER:"""

        self.prompt = PromptTemplate.from_template(template)
        print("TaxMate Hybrid RAG Engine ready!")

    async def generate_answer(self, user_query: str, chat_history: list = None) -> dict:
        """
        The asynchronous function called by the API route to process a user's question.
        """

        # 1. Format the Chat History for the LLM
        history_text = "No previous history."
        if chat_history and len(chat_history) > 0:
            history_text = ""
            # We only grab the last 4 messages to save tokens and prevent distraction
            recent_history = chat_history[-4:] 
            for msg in recent_history:
                # We expect the schema to pass us dictionaries or objects with 'role' and 'content'
                role = msg.role.upper()
                content = msg.content
                history_text += f"{role}: {content}\n"

        # --- METADATA FILTERING ROUTER ---
        # If the user asks about rates, slabs, or percentages, force Chroma to only look at the Rate Card.
        search_filter = None
        if any(keyword in user_query.lower() for keyword in ["rate", "slab", "percentage", "how much"]):
            print("[DEBUG] Rate query detected. Restricting search to TaxMate Rate Card.")
            search_filter = {"source": "TaxMate_Tax_Rate_Card_TY2027.pdf"}
        else:
            print("[DEBUG] General legal query. Searching all documents.")

        # Step A: Retrieve chunks (This is synchronous in LangChain, but wrapped in an async route)
        retrieved_docs = self.retriever.invoke(user_query, filter=search_filter)
        
        # Step B: Format the context with structural metadata
        formatted_context = ""
        sources = set()

        # --- THE AUDIT BLOCK ---
        print(f"\n[AUDIT] User Question: {user_query}")
        print("=" * 50)
        
        for i, doc in enumerate(retrieved_docs, start=1):
            formatted_context += f"\n--- Document {i} ---\n"
            formatted_context += f"METADATA: {doc.metadata}\n"
            formatted_context += f"TEXT:\n{doc.page_content}\n"

            # Print exactly what ChromaDB found so you can read it in the terminal
            print(f"--- CHUNK {i} PREVIEW ({doc.metadata.get('source')}) ---")
            print(doc.page_content[:300] + "...\n") # Print first 300 chars

            # Extract sources dynamically for the API response
            sources.add(doc.metadata.get("source", "Unknown Document"))

        print("=" * 50)

        # Step C: Build the prompt
        final_prompt = self.prompt.invoke({
            "chat_history": chat_history,
            "context": formatted_context,
            "question": user_query
        })
        
        # Step D: Call the LLM
        # We use .ainvoke() instead of .invoke() for asynchronous execution!
        response = await self.llm.ainvoke(final_prompt)
        
        # Return the data formatted for our Pydantic TaxResponse schema
        return {
            "answer": response.content,
            "sources": list(sources)
        }

# Instantiate the engine globally so the router can import this exact instance
rag_engine = TaxMateRAG()