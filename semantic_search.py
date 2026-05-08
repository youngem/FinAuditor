"""
Semantic Search Engine
Uses sentence-transformers for semantic understanding of transcripts
"""
import re
import logging
import numpy as np
from typing import List, Dict
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SemanticSearchEngine:
    """
    Semantic search using vector embeddings
    Replaces regex-based search with deep learning
    """

    def __init__(self, transcript_path: str, model_name: str = 'all-MiniLM-L6-v2'):
        """
        Initialize semantic search engine

        Args:
            transcript_path: Path to transcript file
            model_name: Sentence-transformer model name
        """
        self.transcript_path = transcript_path
        self.model = SentenceTransformer(model_name)

        logger.info(f"Loading transcript from {transcript_path}")
        with open(transcript_path, 'r', encoding='utf-8') as f:
            full_text = f.read()

        self.chunks = self._chunk_transcript(full_text)
        logger.info(f"Created {len(self.chunks)} chunks")

        if self.chunks:
            logger.info("Generating embeddings...")
            self.embeddings = self.model.encode(
                self.chunks,
                batch_size=32,
                show_progress_bar=False
            )
            logger.info("Semantic search engine ready")
        else:
            self.embeddings = np.array([])
            logger.warning("No chunks created - search will return empty results")

    def _chunk_transcript(self, text: str, min_length: int = 50, max_length: int = 1000) -> List[str]:
        """
        Split transcript into paragraphs using blank lines to preserve context.

        Args:
            text: Full transcript text
            min_length: Minimum chunk length
            max_length: Maximum chunk length

        Returns:
            List of chunks
        """
        # Split by double newlines (paragraphs)
        raw_chunks = [chunk.strip() for chunk in re.split(r'\n\s*\n', text) if chunk.strip()]

        # Filter by minimum length
        filtered_chunks = [chunk for chunk in raw_chunks if len(chunk) >= min_length]

        # Split very long chunks
        final_chunks = []
        for chunk in filtered_chunks:
            if len(chunk) <= max_length:
                final_chunks.append(chunk)
            else:
                # Split by sentences
                sentences = re.split(r'(?<=[.!?])\s+', chunk)
                current_chunk = ""
                for sentence in sentences:
                    if len(current_chunk) + len(sentence) <= max_length:
                        current_chunk += " " + sentence if current_chunk else sentence
                    else:
                        if current_chunk:
                            final_chunks.append(current_chunk.strip())
                        current_chunk = sentence
                if current_chunk:
                    final_chunks.append(current_chunk.strip())

        logger.info(f"Created {len(final_chunks)} valid chunks from transcript")
        return final_chunks

    def search(self, query: str, top_k: int = 3, threshold: float = 0.25) -> List[Dict]:
        """
        Semantic search for relevant chunks

        Args:
            query: Search query
            top_k: Number of results to return
            threshold: Minimum similarity score

        Returns:
            List of result dictionaries
        """
        if not query or len(self.chunks) == 0:
            return []

        # Encode query
        query_embedding = self.model.encode([query])

        # Calculate similarities
        similarities = cosine_similarity(query_embedding, self.embeddings)[0]

        # Get top indices
        top_indices = np.argsort(similarities)[-top_k:][::-1]

        results = []
        for idx in top_indices:
            score = similarities[idx]
            if score >= threshold:
                chunk = self.chunks[idx]

                # Try to extract speaker
                speaker = 'Unknown'
                text = chunk

                # Common patterns: "Speaker Name:" or "[Speaker Name]"
                speaker_match = re.match(r'^([A-Z][a-zA-Z\s]+):\s*', chunk)
                if speaker_match:
                    speaker = speaker_match.group(1).strip()
                    text = chunk[speaker_match.end():].strip()
                else:
                    bracket_match = re.match(r'^\[([^\]]+)\]\s*', chunk)
                    if bracket_match:
                        speaker = bracket_match.group(1).strip()
                        text = chunk[bracket_match.end():].strip()

                results.append({
                    'text': text,
                    'full_text': chunk,
                    'score': float(score),
                    'speaker': speaker,
                    'index': int(idx)
                })

        logger.debug(f"Found {len(results)} results for query: '{query[:50]}...'")
        return results

    def get_context_around(self, index: int, window: int = 1) -> str:
        """
        Get context around a specific chunk

        Args:
            index: Chunk index
            window: Number of chunks before/after to include

        Returns:
            Combined context string
        """
        start = max(0, index - window)
        end = min(len(self.chunks), index + window + 1)

        return "\n\n".join(self.chunks[start:end])

    def get_full_transcript(self) -> str:
        """
        Get the full transcript text

        Returns:
            Full transcript as string
        """
        with open(self.transcript_path, 'r', encoding='utf-8') as f:
            return f.read()

    def get_summary(self) -> Dict:
        """Get summary statistics about the transcript"""
        return {
            'path': self.transcript_path,
            'num_chunks': len(self.chunks),
            'total_chars': sum(len(c) for c in self.chunks),
            'avg_chunk_length': np.mean([len(c) for c in self.chunks]) if self.chunks else 0
        }


if __name__ == "__main__":
    import sys

    # Test with a sample transcript
    test_path = "ECTsum/ABM_q3_2021/source.txt" if len(sys.argv) < 2 else sys.argv[1]

    if not os.path.exists(test_path):
        print(f"Test file not found: {test_path}")
        print("Please provide a valid transcript path")
        sys.exit(1)

    engine = SemanticSearchEngine(test_path)

    print("\n=== Transcript Summary ===")
    summary = engine.get_summary()
    for k, v in summary.items():
        print(f"  {k}: {v}")

    queries = [
        "revenue growth",
        "earnings per share EPS",
        "profit margin",
        "guidance forecast"
    ]

    for query in queries:
        print(f"\n=== Search: '{query}' ===")
        results = engine.search(query, top_k=2)

        for i, result in enumerate(results, 1):
            print(f"\nResult {i} (score: {result['score']:.3f})")
            print(f"  Speaker: {result['speaker']}")
            print(f"  Text: {result['text'][:150]}...")
