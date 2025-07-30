import asyncio 
from dataclasses import dataclass
from datetime import datetime
from typing import List, Dict, Any, Optional
import aiohttp
from serpapi import GoogleSearch
from tavily import TavilyClient
import json

@dataclass
class SearchResult:
    """Unified search result format with metadata"""
    title: str
    url: str
    snippet: str
    content: Optional[str] = None
    source_api: str = ""
    timestamp_retrieved: datetime = None
    published_date: Optional[datetime] = None
    author: Optional[str] = None
    domain: str = ""
    language: Optional[str] = None
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if not self.snippet:
            print(f"WARNING: Empty snippet for {self.url}")
        if self.timestamp_retrieved is None:
            self.timestamp_retrieved = datetime.now()
        if self.metadata is None:
            self.metadata = {}
        # Extract domain from URL
        from urllib.parse import urlparse
        self.domain = urlparse(self.url).netloc

class UnifiedSearchCollector:
    def __init__(self, api_keys: Dict[str, str]):
        self.api_keys = api_keys
        self.results_cache = {}
        

    async def collect_from_serpapi(self, query: str, num_results: int = 10) -> List[SearchResult]:
        """Collect results from SERPAPI with rich metadata (non-blocking)"""
        params = {
            "q": query,
            "api_key": self.api_keys.get("serpapi"),
            "num": num_results,
            "engine": "google",
            "hl": "en",
            "gl": "us"
        }

        # Define a sync wrapper for blocking call
        def fetch_results():
            search = GoogleSearch(params)
            return search.get_dict()

        # Run in executor to avoid blocking event loop
        loop = asyncio.get_event_loop()
        try:
            results = await loop.run_in_executor(None, fetch_results)
            # DEBUG: Print what SerpAPI returns
            print("\n=== SERPAPI RAW RESPONSE ===")
            print(f"Keys in response: {list(results.keys())}")
            if "organic_results" in results and results["organic_results"]:
                print(f"First result: {json.dumps(results['organic_results'][0], indent=2)}")
            print("===========================")
        except Exception as e:
            print(f"SERPAPI request failed: {e}")
            return []

        search_results = []
        for organic_result in results.get("organic_results", []):
            result = SearchResult(
                title=organic_result.get("title", ""),
                url=organic_result.get("link", ""),
                snippet=organic_result.get("snippet", ""),
                source_api="serpapi",
                metadata={
                    "position": organic_result.get("position"),
                    "cached_page_link": organic_result.get("cached_page_link"),
                    "related_pages_link": organic_result.get("related_pages_link"),
                    "serpapi_pagination": results.get("serpapi_pagination", {})
                }
            )
            search_results.append(result)

        return search_results

    
    async def collect_from_tavily(self, query: str, num_results: int = 10) -> List[SearchResult]:
        """Collect from Tavily API - optimized for AI/LLM use"""
        client = TavilyClient(api_key=self.api_keys.get("tavily"))
        
        response = client.search(
            query=query,
            max_results=num_results,
            # include_raw_content=True,  # Get full content for better evaluation
            # include_domains=[],  # Can restrict to specific domains
            # exclude_domains=[]
        )
        
        search_results = []
        for result in response.get("results", []):
            search_result = SearchResult(
                title=result.get("title", ""),
                url=result.get("url", ""),
                snippet=(
                    result.get("snippet") or 
                    result.get("text") or 
                    result.get("description") or 
                    result.get("content", "")[:200] or
                    result.get("raw_content", "")[:200] or
                    "No snippet available"
                ),
                content=result.get("raw_content", "") or result.get("content", ""),
                source_api="tavily",
                published_date=self._parse_date(result.get("published_date")),
                metadata={
                    "score": result.get("score"),
                    "highlight": result.get("highlight"),
                    "keywords": result.get("keywords", [])
                }
            )
            search_results.append(search_result)
            
        return search_results
    
    async def collect_from_brave(self, query: str, num_results: int = 10) -> List[SearchResult]:
        """Collect from Brave Search API"""
        headers = {
            "Accept": "application/json",
            "X-Subscription-Token": self.api_keys.get("brave")
        }
        
        params = {
            "q": query,
            "count": num_results,
            "text_decorations": "true",
            "country": "us",
            "lang": "en"
        }
        
        async with aiohttp.ClientSession() as session:
            async with session.get(
                "https://api.search.brave.com/res/v1/web/search",
                headers=headers,
                params=params
            ) as response:
                data = await response.json()
        
        search_results = []
        for result in data.get("web", {}).get("results", []):
            search_result = SearchResult(
                title=result.get("title", ""),
                url=result.get("url", ""),
                snippet=result.get("description", ""),
                source_api="brave",
                language=result.get("language"),
                metadata={
                    "age": result.get("age"),
                    "family_friendly": result.get("family_friendly"),
                    "extra_snippets": result.get("extra_snippets", [])
                }
            )
            search_results.append(search_result)
            
        return search_results
    
    async def collect_all_sources(self, query: str, num_results: int = 10) -> Dict[str, List[SearchResult]]:
        """Collect from all configured sources in parallel with domain balancing"""
        tasks = []
        
        if "serpapi" in self.api_keys:
            tasks.append(("serpapi", self.collect_from_serpapi(query, num_results)))
        if "tavily" in self.api_keys:
            tasks.append(("tavily", self.collect_from_tavily(query, num_results)))
        if "brave" in self.api_keys:
            tasks.append(("brave", self.collect_from_brave(query, num_results)))
        
        results = {}
        for source, task in tasks:
            try:
                source_results = await task
                # Apply domain balancing to prevent over-concentration
                results[source] = self._balance_domains(source_results, max_per_domain=3)
            except Exception as e:
                print(f"Error collecting from {source}: {e}")
                results[source] = []
                
        return results
    
    def _balance_domains(self, results: List[SearchResult], max_per_domain: int = 3) -> List[SearchResult]:
        """Balance results to prevent domain over-concentration"""
        if not results:
            return results
            
        domain_counts = {}
        balanced_results = []
        
        # Sort by quality indicators (title length, snippet presence) as proxy
        sorted_results = sorted(results, key=lambda r: (
            len(r.title) + len(r.snippet or ''),
            bool(r.content),
            r.timestamp_retrieved
        ), reverse=True)
        
        for result in sorted_results:
            domain = result.domain
            if domain_counts.get(domain, 0) < max_per_domain:
                balanced_results.append(result)
                domain_counts[domain] = domain_counts.get(domain, 0) + 1
                
        return balanced_results
    
    def _parse_date(self, date_str: Optional[str]) -> Optional[datetime]:
        """Parse various date formats"""
        if not date_str:
            return None
        try:
            # Add more date parsing logic as needed
            return datetime.fromisoformat(date_str.replace('Z', '+00:00'))
        except:
            return None