"""
AgriVerse - RAG Chat with TinyLlama via Ollama
No sentence-transformers required!
"""

import os
import requests
import json
from typing import Dict, List, Optional

try:
    from .rag_ingest import SimpleRAGIngestor
except ImportError:
    from rag_ingest import SimpleRAGIngestor


class TinyLlamaRAGChat:
    """RAG Chatbot using TinyLlama via Ollama."""
    
    OLLAMA_URL = "http://localhost:11434"
    MODEL_NAME = "tinyllama"
    
    SYSTEM_PROMPT = """You are AgriVerse Assistant, an expert agricultural advisor for Indian farmers.

RULES:
1. Answer ONLY based on the provided context
2. If context lacks info, say "I don't have specific information about this"
3. Give practical, actionable advice
4. Use simple language farmers understand
5. Be concise but helpful

Context from agricultural documents:
{context}

Question: {question}

Answer:"""

    def __init__(self, pdf_dir: str = None, db_dir: str = None):
        self.pdf_dir = pdf_dir
        self.db_dir = db_dir
        self.ingestor = None
        self.is_initialized = False
        self.ollama_available = False
    
    def _check_ollama(self) -> bool:
        """Check if Ollama is running."""
        try:
            response = requests.get(f"{self.OLLAMA_URL}/api/tags", timeout=5)
            if response.status_code == 200:
                models = response.json().get('models', [])
                model_names = [m.get('name', '').split(':')[0] for m in models]
                print(f"[INFO] Ollama running. Models: {model_names}")
                
                if self.MODEL_NAME not in model_names and 'tinyllama' not in str(model_names):
                    print(f"[WARNING] {self.MODEL_NAME} not found")
                    print(f"[INFO] Run: ollama pull {self.MODEL_NAME}")
                    return False
                
                self.ollama_available = True
                return True
        except requests.exceptions.ConnectionError:
            print("[WARNING] Ollama not running")
            print("[INFO] Start with: ollama serve")
        except Exception as e:
            print(f"[WARNING] Ollama check error: {e}")
        
        return False
    
    def initialize(self, force_rebuild: bool = False) -> bool:
        """Initialize the RAG system."""
        print("=" * 50)
        print("Initializing TinyLlama RAG Chatbot")
        print("=" * 50)
        
        # Check Ollama
        print("\n[Step 1/2] Checking Ollama...")
        self._check_ollama()
        
        # Initialize ingestor
        print("\n[Step 2/2] Loading document database...")
        self.ingestor = SimpleRAGIngestor(
            pdf_dir=self.pdf_dir,
            db_dir=self.db_dir
        )
        self.ingestor.ingest(force_rebuild=force_rebuild)
        
        self.is_initialized = True
        
        print("\n" + "=" * 50)
        print("✓ RAG Chatbot Ready!")
        print(f"  Ollama: {'✓' if self.ollama_available else '✗ (retrieval-only mode)'}")
        print(f"  Documents: {len(self.ingestor.chunks)} chunks")
        print("=" * 50)
        
        return True
    
    def _call_ollama(self, prompt: str) -> str:
        """Call TinyLlama via Ollama API."""
        try:
            response = requests.post(
                f"{self.OLLAMA_URL}/api/generate",
                json={
                    "model": self.MODEL_NAME,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.3,
                        "num_ctx": 2048,
                        "num_predict": 512
                    }
                },
                timeout=60
            )
            
            if response.status_code == 200:
                return response.json().get('response', '')
            else:
                print(f"[WARNING] Ollama error: {response.status_code}")
                return None
                
        except Exception as e:
            print(f"[WARNING] Ollama call failed: {e}")
            return None
    
    def _retrieve_context(self, query: str, top_k: int = 4) -> tuple:
        """Retrieve relevant chunks."""
        if self.ingestor is None:
            return "", []
        
        results = self.ingestor.search(query, top_k=top_k)
        
        if not results:
            return "", []
        
        context_parts = []
        sources = []
        
        for chunk in results:
            context_parts.append(chunk['content'])
            sources.append({
                'source': chunk['source'],
                'page': chunk['page'],
                'preview': chunk['content'][:150] + "..."
            })
        
        context = "\n\n---\n\n".join(context_parts)
        return context, sources
    
    def chat(self, question: str) -> Dict:
        """Process a question and return response."""
        result = {
            'question': question,
            'answer': '',
            'sources': [],
            'mode': 'unknown',
            'success': False
        }
        
        if not self.is_initialized:
            result['answer'] = "Chatbot not initialized. Please wait..."
            result['mode'] = 'error'
            return result
        
        # Retrieve context
        context, sources = self._retrieve_context(question)
        result['sources'] = sources
        
        if not context:
            result['answer'] = ("I couldn't find relevant information in my agricultural documents. "
                              "Try rephrasing your question or ask about crops, fertilizers, or farming practices.")
            result['mode'] = 'no_context'
            result['success'] = True
            return result
        
        # Try LLM response
        if self.ollama_available:
            prompt = self.SYSTEM_PROMPT.format(context=context, question=question)
            
            print("[INFO] Generating response with TinyLlama...")
            llm_response = self._call_ollama(prompt)
            
            if llm_response:
                result['answer'] = llm_response.strip()
                result['mode'] = 'rag'
                result['success'] = True
                return result
        
        # Fallback: retrieval-only mode
        result['mode'] = 'retrieval_only'
        result['answer'] = self._format_retrieval_response(sources)
        result['success'] = True
        
        return result
    
    def _format_retrieval_response(self, sources: List[Dict]) -> str:
        """Format response when LLM unavailable."""
        response = "**Based on agricultural documents:**\n\n"
        
        for i, src in enumerate(sources[:3], 1):
            response += f"**Source {i}** ({src['source']}, Page {src['page']}):\n"
            response += f"{src['preview']}\n\n"
        
        response += "---\n*Note: AI model unavailable. Run `ollama serve` for full responses.*"
        
        return response
    
    def get_status(self) -> Dict:
        """Get chatbot status."""
        return {
            'initialized': self.is_initialized,
            'ollama_available': self.ollama_available,
            'model': self.MODEL_NAME,
            'chunks_loaded': len(self.ingestor.chunks) if self.ingestor else 0
        }


# Global instance
_chatbot = None

def get_chatbot() -> TinyLlamaRAGChat:
    global _chatbot
    if _chatbot is None:
        _chatbot = TinyLlamaRAGChat()
    return _chatbot


if __name__ == "__main__":
    print("AgriVerse TinyLlama RAG Chat")
    print("=" * 50)
    
    chatbot = TinyLlamaRAGChat()
    
    if chatbot.initialize():
        print("\nType 'quit' to exit\n")
        
        while True:
            try:
                question = input("🌾 You: ").strip()
                
                if not question:
                    continue
                if question.lower() == 'quit':
                    break
                
                response = chatbot.chat(question)
                
                print(f"\n🤖 Assistant ({response['mode']}):")
                print(response['answer'])
                
                if response['sources']:
                    print("\n📚 Sources:")
                    for src in response['sources'][:2]:
                        print(f"   - {src['source']} (Page {src['page']})")
                print()
                
            except KeyboardInterrupt:
                break
        
        print("Goodbye!")
