from fastapi import FastAPI
from app.api.routes import router as api_router
from fastapi.middleware.cors import CORSMiddleware

# 1. Initialize the FastAPI application
# This creates the core engine that listens for web traffic
app = FastAPI(
    title="TaxMate Enterprise API",
    description="RAG-powered Pakistani Tax Assistant",
    version="1.0.0"
)

# Wire the router into the main app
# prefix="/api" means all routes inside routes.py will start with /api (e.g., /api/ask)
# tags=["Chatbot"] organizes our automatic documentation
app.include_router(api_router, prefix="/api", tags=["Chatbot"])


# 2. Define a "Route" (an Endpoint)
# The @ is a Python Decorator. It tells FastAPI: "If someone visits the root URL ('/'), 
# trigger the function directly below this line."
@app.get("/")
async def health_check():
    """A simple endpoint to prove the server is alive."""
    
    # FastAPI automatically converts Python dictionaries into web-standard JSON!
    return {
        "status": "online",
        "message": "TaxMate Engine is running perfectly.",
        "database": "Ready to connect."
    }

# --- NEW: CORS Security Configuration ---
# In production, replace ["*"] with the exact URL of your frontend (e.g., ["https://taxmate.pk"])
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all websites to make requests (for local development)
    allow_credentials=True,
    allow_methods=["*"],  # Allows GET, POST, PUT, DELETE, etc.
    allow_headers=["*"],  # Allows all headers
)
# ----------------------------------------