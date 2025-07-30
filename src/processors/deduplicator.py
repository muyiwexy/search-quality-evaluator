from rapidfuzz import fuzz, process
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from datasketch import MinHash, MinHashLSH
from typing import List, Set

from src.collectors.unified_collector import SearchResult

class SearchResultDeduplicator:
    def __init__(self, similarity_threshold: float = 0.85):
        self.similarity_threshold = similarity_threshold
        self.sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.lsh = MinHashLSH(threshold=0.7, num_perm=128)
        
    def deduplicate_results(self, results: List[SearchResult]) -> List[SearchResult]:
        """Multi-stage deduplication pipeline"""
        # Stage 1: Exact URL matching
        results = self._remove_duplicate_urls(results)
        
        # Stage 2: Near-duplicate detection with MinHash
        results = self._remove_near_duplicates_minhash(results)
        
        # Stage 3: Semantic similarity clustering
        results = self._remove_semantic_duplicates(results)
        
        # Stage 4: Circular reference detection
        results = self._remove_circular_references(results)
        
        return results
    
    def _remove_duplicate_urls(self, results: List[SearchResult]) -> List[SearchResult]:
        """Remove exact URL duplicates, keeping the one with most metadata"""
        url_map = {}
        for result in results:
            if result.url not in url_map:
                url_map[result.url] = result
            else:
                # Keep the result with more content/metadata
                existing = url_map[result.url]
                if len(str(result.content or "")) > len(str(existing.content or "")):
                    url_map[result.url] = result
        
        return list(url_map.values())
    
    def _remove_near_duplicates_minhash(self, results: List[SearchResult]) -> List[SearchResult]:
        """Use MinHash LSH for efficient near-duplicate detection"""
        unique_results = []
        
        for i, result in enumerate(results):
            # Create MinHash for the content
            content = f"{result.title} {result.snippet} {result.content or ''}"
            minhash = MinHash(num_perm=128)
            
            for word in content.lower().split():
                minhash.update(word.encode('utf8'))
            
            # Check if similar document exists
            similar_docs = self.lsh.query(minhash)
            
            if not similar_docs:
                # No similar documents found, add to unique results
                self.lsh.insert(f"doc_{i}", minhash)
                unique_results.append(result)
            else:
                # Check similarity scores to decide
                should_add = True
                for doc_id in similar_docs:
                    existing_idx = int(doc_id.split('_')[1])
                    if existing_idx < len(unique_results):
                        existing_result = unique_results[existing_idx]
                        similarity = self._calculate_fuzzy_similarity(result, existing_result)
                        
                        if similarity > self.similarity_threshold:
                            should_add = False
                            break
                
                if should_add:
                    self.lsh.insert(f"doc_{i}", minhash)
                    unique_results.append(result)
        
        return unique_results
    
    def _remove_semantic_duplicates(self, results: List[SearchResult]) -> List[SearchResult]:
        """Remove semantically similar content using embeddings"""
        if len(results) <= 1:
            return results
        
        # Generate embeddings for all results
        texts = [f"{r.title} {r.snippet}" for r in results]
        embeddings = self.sentence_model.encode(texts)
        
        # Calculate pairwise similarities
        similarity_matrix = cosine_similarity(embeddings)
        
        # Track which results to keep
        keep_indices = set(range(len(results)))
        
        for i in range(len(results)):
            if i not in keep_indices:
                continue
                
            for j in range(i + 1, len(results)):
                if j not in keep_indices:
                    continue
                    
                if similarity_matrix[i][j] > self.similarity_threshold:
                    # Keep the result with more content or better metadata
                    if self._should_keep_first(results[i], results[j]):
                        keep_indices.discard(j)
                    else:
                        keep_indices.discard(i)
                        break
        
        return [results[i] for i in sorted(keep_indices)]
    
    def _remove_circular_references(self, results: List[SearchResult]) -> List[SearchResult]:
        """Detect and remove circular references (sites referencing each other)"""
        # Build reference graph
        reference_graph = {}
        
        for result in results:
            # Extract referenced domains from content
            referenced_domains = self._extract_referenced_domains(result)
            reference_graph[result.domain] = referenced_domains
        
        # Detect circular references
        circular_pairs = set()
        for domain1, refs1 in reference_graph.items():
            for domain2 in refs1:
                if domain2 in reference_graph and domain1 in reference_graph[domain2]:
                    circular_pairs.add(tuple(sorted([domain1, domain2])))
        
        # Remove one result from each circular pair
        domains_to_remove = set()
        for domain1, domain2 in circular_pairs:
            # Keep the one with higher authority or more content
            result1 = next((r for r in results if r.domain == domain1), None)
            result2 = next((r for r in results if r.domain == domain2), None)
            
            if result1 and result2:
                if self._calculate_authority_score(result1) < self._calculate_authority_score(result2):
                    domains_to_remove.add(domain1)
                else:
                    domains_to_remove.add(domain2)
        
        return [r for r in results if r.domain not in domains_to_remove]
    
    def _calculate_fuzzy_similarity(self, result1: SearchResult, result2: SearchResult) -> float:
        """Calculate fuzzy string similarity between two results"""
        text1 = f"{result1.title} {result1.snippet}"
        text2 = f"{result2.title} {result2.snippet}"
        
        # Use weighted ratio for best results
        title_sim = fuzz.ratio(result1.title, result2.title) / 100
        content_sim = fuzz.WRatio(text1, text2) / 100
        
        # Weight title similarity higher
        return 0.4 * title_sim + 0.6 * content_sim
    
    def _should_keep_first(self, result1: SearchResult, result2: SearchResult) -> bool:
        """Decide which result to keep based on quality signals"""
        score1 = 0
        score2 = 0
        
        # Prefer results with more content
        score1 += len(result1.content or "") > len(result2.content or "")
        score2 += len(result2.content or "") > len(result1.content or "")
        
        # Prefer results with publish dates
        score1 += result1.published_date is not None
        score2 += result2.published_date is not None
        
        # Prefer results from certain APIs (Tavily is optimized for AI)
        api_preference = {"tavily": 3, "serpapi": 2, "brave": 1}
        score1 += api_preference.get(result1.source_api, 0)
        score2 += api_preference.get(result2.source_api, 0)
        
        return score1 >= score2
    
    def _extract_referenced_domains(self, result: SearchResult) -> Set[str]:
        """Extract domains referenced in the content"""
        import re
        domains = set()
        
        content = f"{result.snippet} {result.content or ''}"
        # Simple regex for domain extraction
        domain_pattern = r'(?:https?://)?(?:www\.)?([a-zA-Z0-9-]+\.[a-zA-Z]{2,})'
        
        for match in re.findall(domain_pattern, content):
            if match != result.domain:
                domains.add(match)
        
        return domains
    
    def _calculate_authority_score(self, result: SearchResult) -> float:
        """Calculate authority score based on various signals"""
        score = 0.0
        
        # Domain authority indicators
        authority_domains = {
            ".gov": 1.0, ".edu": 0.9, ".org": 0.7,
            "wikipedia.org": 0.9, "reuters.com": 0.8,
            "bloomberg.com": 0.8, "nature.com": 0.9
        }
        
        for domain, weight in authority_domains.items():
            if domain in result.domain:
                score += weight
                break
        
        # Metadata quality signals
        if result.published_date:
            score += 0.2
        if result.author:
            score += 0.1
        if result.metadata.get("score"):
            score += float(result.metadata["score"]) * 0.3
        
        return score
