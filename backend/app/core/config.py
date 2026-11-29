import os
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    """
    Enterprise configuration manager. 
    It automatically reads the .env file and validates that critical keys exist.
    """
    PROJECT_NAME: str = "TaxMate Enterprise API"
    ENVIRONMENT: str = "development"
    OPENAI_API_KEY: str

    class Config:
        # Tells the app to look for the .env file in the backend root
        env_file = ".env"
        env_file_encoding = 'utf-8'

# Instantiate the settings so other files can import them safely
settings = Settings()