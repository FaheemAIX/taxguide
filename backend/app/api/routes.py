from fastapi import APIRouter, HTTPException
from app.models.schemas import TaxQuery, TaxResponse
from app.services.rag_engine import rag_engine
import time

# 1. Initialize the Router
# This is like a mini-FastAPI app that we will plug into main.py later
router = APIRouter()

# 2. Define the POST endpoint
# - @router.post means this endpoint accepts data (the user's question)
# - response_model=TaxResponse tells FastAPI to automatically format our output to match the schema
@router.post("/ask", response_model=TaxResponse)
async def ask_taxmate(query: TaxQuery):
    """
    Accepts a tax question, routes it to the RAG engine, and returns the answer.
    """
    # Start a timer to measure performance
    start_time = time.time()
    
    # # ---------------------------------------------------------
    # # DUMMY LOGIC: We will replace this with rag_engine.py next!
    # # ---------------------------------------------------------
    # print(f"Server received valid question: {query.question}")

    # fake_answer = f"This is a placeholder answer for: '{query.question}'. The database is not connected yet."
    # fake_sources = ["TaxMate_Tax_Rate_Card_TY2027.pdf"]

    # ---------------------------------------------------------
    # AI BRAIN LOGIC: We will call rag_engine.py for correct response
    # ---------------------------------------------------------
    
    # 1. Hand the validated question to the RAG engine
    # We use 'await' because generate_answer is an asynchronous function
    try:
        rag_result = await rag_engine.generate_answer(query.question, chat_history=query.chat_history)
        
        # Calculate how long the request took
        process_time = round(time.time() - start_time, 2)
        
        # 3. Return the data exactly as defined in our TaxResponse schema
        return TaxResponse(
            answer=rag_result["answer"],
            sources=rag_result["sources"],
            processing_time_seconds=process_time
        )

    except Exception as e:
        # If ANYTHING fails (Chroma crashes, OpenAI times out, etc.), the code jumps here.
        # We log the exact technical error to the server console for the developer to see:
        print(f"[CRITICAL ERROR] RAG Engine failed: {str(e)}")
        
        # We raise a clean, safe HTTP 500 error to the user's browser, hiding the technical details.
        raise HTTPException(
            status_code=500, 
            detail="TaxMate is currently experiencing high traffic or an internal error. Please try again in a moment."
        )
