import asyncio
import os
from app.src.e5Large import E5Large
from loguru import logger
import sys
from dotenv import load_dotenv

load_dotenv()

# Configure logger to stdout
logger.remove()
logger.add(sys.stdout, level="INFO")

async def main():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        logger.error("OPENAI_API_KEY not found in environment!")
        return

    logger.info("Initializing E5Large (GMS version)...")
    strategy = E5Large()
    
    query = "This is a test query to verify GMS embedding."
    logger.info(f"Embedding query: '{query}'")
    
    try:
        result = await strategy.embed(query)
        embedding = result["embedding"]
        dimension = result["dimension"]
        
        logger.info(f"Success! Dimension: {dimension}")
        logger.info(f"Embedding sample: {embedding[:5]}...")
        
        if dimension == 3072:
             logger.info("Dimension matches text-embedding-3-large default.")
        else:
             logger.warning(f"Dimension {dimension} might not match expected 3072 if using text-embedding-3-large.")

    except Exception as e:
        logger.error(f"Verification failed: {e}")

if __name__ == "__main__":
    asyncio.run(main())
