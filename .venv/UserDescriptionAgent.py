import os
import json
import uuid
from typing import List, Dict, Any
from dotenv import load_dotenv
from google import genai
import chromadb
from chromadb.config import Settings
import time
load_dotenv()


class JobSuitabilityAgent:
    def __init__(self):
        self.api_key = os.environ.get("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY not found in environment variables")

        self.client = genai.Client(api_key=self.api_key)

        # Initialize ChromaDB
        # Using a persistent client to save data
        self.chroma_client = chromadb.PersistentClient(path="./chroma_db")
        try:
            self.collection = self.chroma_client.get_collection(name="chat_history")
        except:
            self.collection = self.chroma_client.create_collection(name="chat_history")

    def get_embedding(self, text: str) -> List[float]:
        """Generate embeddings using Gemini's embedding model."""
        response = self.client.models.embed_content(
            model="models/gemini-embedding-2",
            contents=text,
            config={'task_type': 'retrieval_query'}
        )
        return response.embeddings[0].values

    def ingest_chat_history(self, json_path: str):
        """Loads ChatGPT export and parses it into the vector database."""
        if not os.path.exists(json_path):
            print(f"Error: {json_path} not found.")
            return

        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        print(f"Ingesting {len(data)} conversations...")

        for conv in data:
            title = conv.get("title", "Untitled")
            mapping = conv.get("mapping", {})

            for msg_id, node in mapping.items():
                msg = node.get("message")
                if msg and msg.get("author", {}).get("role") == "user":
                    parts = msg.get("content", {}).get("parts", [])
                    if parts and isinstance(parts[0], str):
                        text = parts[0].strip()
                        if text:
                            # Add to ChromaDB
                            self.collection.add(
                                ids=[str(uuid.uuid4())],
                                embeddings=[self.get_embedding(text)],
                                documents=[text],
                                metadatas=[{"chat_title": title, "role": "user"}]
                            )
        print("Ingestion complete.")

    def generate_keywords(self, job_prompt: str) -> List[str]:
        """KeywordsMaker Agent: Generates 30+ keywords based on job description."""
        prompt = f"""
        You are an expert career analysis AI.

A user describes a job they are looking for.

Your tasks:
1. Identify the profession and specialization
2. Generate EXACTLY 30 high-quality keywords that can be used to analyze user's past chats

Keywords must include a mix of:
- skills
- skills detailed
- tools
- technologies (if relevant)
- concepts
- methodologies
- industry terms

Rules:
- Works for ANY profession (tech, finance, medicine, marketing, law, etc.)
- Be specific (avoid generic words like "work", "job")
- No duplicates
- Keep keywords short (1–3 words)
- Return ONLY a valid JSON array of 50 strings
- No soft skills

User input:
{job_prompt}
Return ONLY a JSON list of strings.
        """

        response = self.client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )

        try:
            # Clean JSON response
            text = response.text.replace("```json", "").replace("```", "").strip()
            return json.loads(text)
        except:
            print("Error parsing keywords JSON. Using fallback.")
            return job_prompt.split()

    def retrieve_context(self, keywords: List[str], n_results: int = 15) -> str:
        """Search ChromaDB for relevant messages using detected keywords."""
        query_text = " ".join(keywords)
        query_vec = self.get_embedding(query_text)

        results = self.collection.query(
            query_embeddings=[query_vec],
            n_results=n_results
        )

        context = "\n---\n".join(results["documents"][0]) if results["documents"] else ""
        return context

    def perform_suitability_analysis(self, job_prompt: str, context: str) -> Dict[str, Any]:
        """AI_Communication Agent: Analyzes context against job and returns structured JSON."""
        prompt = f"""
        You are an expert recruiter analyzing a candidate's background.

        Target Job: {job_prompt}

        Context from User's Chat History:
        {context}

        Tasks:
        1. Extract the user's name, age, and city if found in context (else use placeholders).
        2. Analyze their suitability for the job based on the messages.

        Return the result in EXACTLY this JSON format:
        {{
            "user_id": {{
                "name": "Name",
                "surname": "Surname",
                "age": 24,
                "info": {{
                    "profession": "Job Title",
                    "description": "Detailed suitability analysis"
                }},
                "city": "City"
            }}
        }}
        """

        response = self.client.models.generate_content(
            model="gemini-2.0-flash",
            contents=prompt
        )

        try:
            text = response.text.replace("```json", "").replace("```", "").strip()
            return json.loads(text)
        except:
            return {"error": "Failed to generate structured result"}


def run_pipeline(job_description: str, data_path: str = "conversations.json"):
    agent = JobSuitabilityAgent()

    # Optional: Ingest data if database is empty (check count)
    if agent.collection.count() == 0:
        agent.ingest_chat_history(data_path)

    print(f"--- Step 1: Generating Keywords for '{job_description}' ---")
    keywords = agent.generate_keywords(job_description)
    print(f"Keywords detected: {keywords[:5]}...")
    time.sleep(60)

    print(f"--- Step 2: Retrieving Relevant Context from ChromaDB ---")
    context = agent.retrieve_context(keywords)

    print(f"--- Step 3: Performing Final Suitability Analysis ---")
    result = agent.perform_suitability_analysis(job_description, context)

    return result


if __name__ == "__main__":
    job = input("Enter the job you're looking for: ")
    analysis = run_pipeline(job)
    print("\n--- FINAL RESULT ---")
    print(json.dumps(analysis, indent=2))
