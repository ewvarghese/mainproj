"""
AgriVerse - Simple RAG Document Ingestion
Uses TinyLlama via Ollama - No sentence-transformers required!
"""

import os
import sys
import json
import hashlib
from typing import List, Dict

try:
    from pypdf import PdfReader
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False
    print("[WARNING] pypdf not installed. Run: pip install pypdf")


class SimpleDocument:
    """Simple document container."""
    def __init__(self, content: str, metadata: dict = None):
        self.content = content
        self.metadata = metadata or {}


class SimpleRAGIngestor:
    """Simplified RAG document ingestion using JSON storage."""
    
    def __init__(self, pdf_dir: str = None, db_dir: str = None):
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        
        self.pdf_dir = pdf_dir or os.path.join(base_dir, "pdfs")
        self.db_dir = db_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), "rag_db")
        
        self.documents = []
        self.chunks = []
        
        os.makedirs(self.pdf_dir, exist_ok=True)
        os.makedirs(self.db_dir, exist_ok=True)
        
        print(f"[INFO] PDF directory: {self.pdf_dir}")
        print(f"[INFO] Database directory: {self.db_dir}")
    
    def get_pdf_files(self) -> List[str]:
        """Get list of PDF files."""
        if not os.path.exists(self.pdf_dir):
            return []
        
        pdf_files = []
        for file in os.listdir(self.pdf_dir):
            if file.lower().endswith('.pdf'):
                pdf_files.append(os.path.join(self.pdf_dir, file))
        
        return pdf_files
    
    def _compute_hash(self, file_paths: List[str]) -> str:
        """Compute hash of PDF files."""
        hash_md5 = hashlib.md5()
        for path in sorted(file_paths):
            if os.path.exists(path):
                hash_md5.update(path.encode())
                hash_md5.update(str(os.path.getmtime(path)).encode())
        return hash_md5.hexdigest()
    
    def load_pdf(self, pdf_path: str) -> List[SimpleDocument]:
        """Load a single PDF file."""
        if not PDF_AVAILABLE:
            print(f"[ERROR] pypdf not available")
            return []
        
        documents = []
        filename = os.path.basename(pdf_path)
        
        try:
            print(f"[INFO] Loading: {filename}")
            reader = PdfReader(pdf_path)
            
            for page_num, page in enumerate(reader.pages, 1):
                text = page.extract_text()
                if text and text.strip():
                    doc = SimpleDocument(
                        content=text.strip(),
                        metadata={
                            'source': filename,
                            'page': page_num,
                            'total_pages': len(reader.pages)
                        }
                    )
                    documents.append(doc)
            
            print(f"[INFO] Loaded {len(documents)} pages from {filename}")
            
        except Exception as e:
            print(f"[WARNING] Error loading {filename}: {e}")
        
        return documents
    
    def load_all_pdfs(self) -> List[SimpleDocument]:
        """Load all PDFs from the pdf directory."""
        pdf_files = self.get_pdf_files()
        
        if not pdf_files:
            print(f"[WARNING] No PDF files found in {self.pdf_dir}")
            return []
        
        print(f"[INFO] Found {len(pdf_files)} PDF files")
        
        all_documents = []
        for pdf_path in pdf_files:
            docs = self.load_pdf(pdf_path)
            all_documents.extend(docs)
        
        self.documents = all_documents
        print(f"[INFO] Total pages loaded: {len(all_documents)}")
        
        return all_documents
    
    def chunk_documents(self, documents: List[SimpleDocument] = None, chunk_size: int = 800, chunk_overlap: int = 150) -> List[Dict]:
        """Split documents into smaller chunks."""
        if documents is None:
            documents = self.documents
        
        if not documents:
            return []
        
        chunks = []
        chunk_id = 0
        
        for doc in documents:
            text = doc.content
            start = 0
            
            while start < len(text):
                end = start + chunk_size
                
                if end < len(text):
                    for sep in ['. ', '.\n', '\n\n', '\n']:
                        last_sep = text[start:end].rfind(sep)
                        if last_sep > chunk_size // 2:
                            end = start + last_sep + len(sep)
                            break
                
                chunk_text = text[start:end].strip()
                
                if chunk_text:
                    chunk = {
                        'id': chunk_id,
                        'content': chunk_text,
                        'source': doc.metadata.get('source', 'Unknown'),
                        'page': doc.metadata.get('page', 0),
                        'keywords': self._extract_keywords(chunk_text)
                    }
                    chunks.append(chunk)
                    chunk_id += 1
                
                start = end - chunk_overlap
                if start < 0:
                    start = 0
                if end >= len(text):
                    break
        
        self.chunks = chunks
        print(f"[INFO] Created {len(chunks)} chunks")
        
        return chunks
    
    def _extract_keywords(self, text: str) -> List[str]:
        """Extract keywords for search."""
        ag_terms = [
            'rice', 'wheat', 'maize', 'cotton', 'sugarcane', 'groundnut', 'soybean',
            'pulses', 'vegetables', 'fruits', 'millet', 'sorghum', 'barley',
            'fertilizer', 'nitrogen', 'phosphorus', 'potassium', 'npk', 'urea', 'dap',
            'irrigation', 'water', 'rainfall', 'drought', 'flood',
            'pest', 'disease', 'insect', 'fungus', 'weed', 'blight', 'rust',
            'soil', 'organic', 'compost', 'manure', 'mulch',
            'kharif', 'rabi', 'zaid', 'monsoon', 'summer', 'winter',
            'sowing', 'harvesting', 'planting', 'transplanting', 'spacing',
            'yield', 'production', 'crop', 'seed', 'variety', 'hybrid',
            'intercrop', 'rotation', 'mixed', 'companion', 'legume'
        ]
        
        text_lower = text.lower()
        found_keywords = [term for term in ag_terms if term in text_lower]
        
        return found_keywords[:10]
    
    def save_database(self) -> bool:
        """Save chunks to JSON database."""
        if not self.chunks:
            print("[ERROR] No chunks to save")
            return False
        
        try:
            db_path = os.path.join(self.db_dir, "chunks_db.json")
            hash_path = os.path.join(self.db_dir, "pdf_hash.txt")
            
            with open(db_path, 'w', encoding='utf-8') as f:
                json.dump(self.chunks, f, ensure_ascii=False, indent=2)
            
            pdf_files = self.get_pdf_files()
            current_hash = self._compute_hash(pdf_files)
            with open(hash_path, 'w') as f:
                f.write(current_hash)
            
            print(f"[INFO] Database saved: {len(self.chunks)} chunks")
            return True
            
        except Exception as e:
            print(f"[ERROR] Failed to save database: {e}")
            return False
    
    def load_database(self) -> bool:
        """Load existing database."""
        db_path = os.path.join(self.db_dir, "chunks_db.json")
        hash_path = os.path.join(self.db_dir, "pdf_hash.txt")
        
        if not os.path.exists(db_path):
            return False
        
        try:
            if os.path.exists(hash_path):
                with open(hash_path, 'r') as f:
                    stored_hash = f.read().strip()
                
                pdf_files = self.get_pdf_files()
                current_hash = self._compute_hash(pdf_files)
                
                if stored_hash != current_hash:
                    print("[INFO] PDFs changed, rebuilding...")
                    return False
            
            with open(db_path, 'r', encoding='utf-8') as f:
                self.chunks = json.load(f)
            
            print(f"[INFO] Loaded database: {len(self.chunks)} chunks")
            return True
            
        except Exception as e:
            print(f"[WARNING] Could not load database: {e}")
            return False
    
    def ingest(self, force_rebuild: bool = False) -> bool:
        """Main ingestion pipeline."""
        print("=" * 50)
        print("Starting RAG Document Ingestion")
        print("=" * 50)
        
        if not force_rebuild and self.load_database():
            print("=" * 50)
            print("✓ Using existing database")
            print("=" * 50)
            return True
        
        documents = self.load_all_pdfs()
        
        if not documents:
            print("[ERROR] No documents loaded")
            return False
        
        self.chunk_documents(documents)
        
        if self.save_database():
            print("=" * 50)
            print("✓ RAG Ingestion Complete!")
            print("=" * 50)
            return True
        
        return False
    
    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        """Keyword-based search."""
        if not self.chunks:
            self.load_database()
        
        if not self.chunks:
            return []
        
        query_lower = query.lower()
        query_words = set(query_lower.split())
        
        scored_chunks = []
        
        for chunk in self.chunks:
            score = 0
            content_lower = chunk['content'].lower()
            
            for word in query_words:
                if len(word) > 2:
                    if word in content_lower:
                        score += content_lower.count(word)
            
            chunk_keywords = set(chunk.get('keywords', []))
            keyword_matches = query_words.intersection(chunk_keywords)
            score += len(keyword_matches) * 3
            
            if score > 0:
                scored_chunks.append((score, chunk))
        
        scored_chunks.sort(key=lambda x: x[0], reverse=True)
        
        return [chunk for _, chunk in scored_chunks[:top_k]]


if __name__ == "__main__":
    print("AgriVerse RAG Document Ingestion")
    print("-" * 40)
    
    ingestor = SimpleRAGIngestor()
    
    pdfs = ingestor.get_pdf_files()
    print(f"\nFound PDF files: {len(pdfs)}")
    for pdf in pdfs:
        print(f"  - {os.path.basename(pdf)}")
    
    if pdfs:
        force = "--force" in sys.argv
        success = ingestor.ingest(force_rebuild=force)
        
        if success:
            print("\n✓ RAG system ready!")
            
            print("\n--- Test Search ---")
            results = ingestor.search("rice fertilizer")
            print(f"Found {len(results)} results")
    else:
        print(f"\nAdd PDF files to: {ingestor.pdf_dir}")
