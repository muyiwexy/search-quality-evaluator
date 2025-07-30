from collections import Counter, defaultdict
from datetime import datetime
import numpy as np
import re
from typing import Any, List, Dict, Optional

from src.collectors.unified_collector import SearchResult

class DiversityAndBiasEvaluator:
    def __init__(self, min_sources: int = 3, max_domain_concentration: float = 0.6):
        self.min_sources = min_sources
        self.max_domain_concentration = max_domain_concentration
        self.perspective_keywords = self._load_perspective_keywords()
        
    def evaluate_diversity(self, results: List[SearchResult]) -> Dict[str, Any]:
        if not results:
            return {
                "source_diversity": {
                    "unique_sources": 0,
                    "diversity_score": 0.0,
                    "unique_domains": []  # <== ensure this exists to avoid KeyError
                },
                "topical_diversity": {"unique_topics": 0, "diversity_score": 0.0,"topic_clusters": 0,},
                "perspective_diversity": {"diverse_perspectives": 0, "unique_perspectives":0,},
                "temporal_diversity": {"temporal_balance": 0.0},
                "geographic_diversity": {"unique_regions": 0},
                "overall_diversity_score": 0.0,
                "recommendations": []
            }

        """Comprehensive diversity evaluation"""
        evaluation = {
            "source_diversity": self._evaluate_source_diversity(results),
            "topical_diversity": self._evaluate_topical_diversity(results),
            "perspective_diversity": self._evaluate_perspective_diversity(results),
            "temporal_diversity": self._evaluate_temporal_diversity(results),
            "geographic_diversity": self._evaluate_geographic_diversity(results),
            "overall_diversity_score": 0.0,
            "recommendations": []
        }
        
        # Calculate overall diversity score
        evaluation["overall_diversity_score"] = self._calculate_overall_diversity_score(evaluation)
        
        # Generate recommendations
        evaluation["recommendations"] = self._generate_diversity_recommendations(evaluation)
        
        return evaluation
    
    def _evaluate_source_diversity(self, results: List[SearchResult]) -> Dict[str, Any]:
        """Evaluate diversity of sources and domains"""
        domains = [r.domain for r in results]
        domain_counts = Counter(domains)
        
        unique_domains = len(domain_counts)
        total_results = len(results)
        
        # Calculate concentration metrics
        domain_concentration = max(domain_counts.values()) / total_results if total_results > 0 else 0
        
        # Calculate Shannon entropy for domain diversity
        domain_entropy = 0.0
        for count in domain_counts.values():
            if count > 0:
                prob = count / total_results
                domain_entropy -= prob * np.log2(prob)
        
        # Identify over-represented domains
        over_represented = [
            domain for domain, count in domain_counts.items()
            if count / total_results > self.max_domain_concentration
        ]
        
        return {
            "unique_domains": unique_domains,
            "domain_entropy": domain_entropy,
            "max_domain_concentration": domain_concentration,
            "over_represented_domains": over_represented,
            "domain_distribution": dict(domain_counts),
            "passes_diversity_threshold": unique_domains >= self.min_sources and domain_concentration <= self.max_domain_concentration
        }
    
    def _evaluate_topical_diversity(self, results: List[SearchResult]) -> Dict[str, Any]:
        """Evaluate diversity of topics covered"""
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.cluster import KMeans
        import numpy as np
        from collections import Counter

        # Handle empty result list gracefully
        if not results:
            return {
                "topic_clusters": 0,
                "topic_distribution": {},
                "topic_entropy": 0.0,
                "cluster_keywords": {}
            }

        texts = [f"{r.title} {r.snippet}" for r in results]

        if len(texts) < 3:
            return {
                "topic_clusters": 1,
                "topic_distribution": {"single_topic": len(texts)},
                "topic_entropy": 0.0,
                "cluster_keywords": {}
            }

        vectorizer = TfidfVectorizer(max_features=100, stop_words='english')
        tfidf_matrix = vectorizer.fit_transform(texts)

        n_clusters = min(5, len(texts) // 2)

        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        clusters = kmeans.fit_predict(tfidf_matrix)

        cluster_counts = Counter(clusters)

        topic_entropy = 0.0
        for count in cluster_counts.values():
            if count > 0:
                prob = count / len(texts)
                topic_entropy -= prob * np.log2(prob)

        feature_names = vectorizer.get_feature_names_out()
        cluster_terms = {}

        for i in range(n_clusters):
            cluster_docs = [j for j, c in enumerate(clusters) if c == i]
            if cluster_docs:
                cluster_tfidf = tfidf_matrix[cluster_docs].mean(axis=0).A.flatten()
                top_indices = cluster_tfidf.argsort()[-5:][::-1]
                cluster_terms[f"topic_{i}"] = [feature_names[idx] for idx in top_indices]

        return {
            "topic_clusters": n_clusters,
            "topic_distribution": dict(cluster_counts),
            "topic_entropy": topic_entropy,
            "cluster_keywords": cluster_terms
        }

    
    def _evaluate_perspective_diversity(self, results: List[SearchResult]) -> Dict[str, Any]:
        """Evaluate diversity of perspectives and viewpoints"""
        perspectives_found = defaultdict(int)
        perspective_examples = defaultdict(list)
        
        for result in results:
            text = f"{result.title} {result.snippet} {result.content or ''}".lower()
            
            # Check for different perspective indicators
            for perspective, keywords in self.perspective_keywords.items():
                for keyword in keywords:
                    if keyword in text:
                        perspectives_found[perspective] += 1
                        if len(perspective_examples[perspective]) < 2:
                            perspective_examples[perspective].append(result.title)
                        break
        
        # Calculate perspective balance
        total_perspectives = sum(perspectives_found.values())
        perspective_distribution = {
            p: count / total_perspectives if total_perspectives > 0 else 0
            for p, count in perspectives_found.items()
        }
        
        # Check for bias indicators
        bias_indicators = self._detect_bias_patterns(results)
        
        return {
            "perspectives_found": dict(perspectives_found),
            "perspective_distribution": perspective_distribution,
            "perspective_examples": dict(perspective_examples),
            "unique_perspectives": len(perspectives_found),
            "bias_indicators": bias_indicators,
            "balance_score": self._calculate_balance_score(perspective_distribution)
        }
    
    def _evaluate_temporal_diversity(self, results: List[SearchResult]) -> Dict[str, Any]:
        """Evaluate temporal distribution of results"""
        dates = []
        for result in results:
            if result.published_date:
                dates.append(result.published_date)
            else:
                # Try to extract date from URL or content for better freshness detection
                extracted_date = self._extract_date_from_url_or_content(result)
                if extracted_date:
                    dates.append(extracted_date)
        
        if not dates:
            return {
                "temporal_range_days": 0,
                "temporal_distribution": {},
                "has_recent_content": False,
                "has_historical_context": False,
                "temporal_balance": 0.0 
            }
        
        # Calculate temporal range
        min_date = min(dates)
        max_date = max(dates)
        temporal_range = (max_date - min_date).days
        
        # Categorize by time periods
        now = datetime.now()
        temporal_categories = {
            "last_week": 0,
            "last_month": 0,
            "last_quarter": 0,
            "last_year": 0,
            "older": 0
        }
        
        for date in dates:
            age_days = (now - date).days
            if age_days <= 7:
                temporal_categories["last_week"] += 1
            elif age_days <= 30:
                temporal_categories["last_month"] += 1
            elif age_days <= 90:
                temporal_categories["last_quarter"] += 1
            elif age_days <= 365:
                temporal_categories["last_year"] += 1
            else:
                temporal_categories["older"] += 1
        
        return {
            "temporal_range_days": temporal_range,
            "temporal_distribution": temporal_categories,
            "has_recent_content": temporal_categories["last_week"] > 0,
            "has_historical_context": temporal_categories["older"] > 0,
            "temporal_balance": self._calculate_temporal_balance(temporal_categories)
        }
    
    def _evaluate_geographic_diversity(self, results: List[SearchResult]) -> Dict[str, Any]:
        """Evaluate geographic diversity of sources and content"""
        geographic_indicators = {
            "us": [".com", "united states", "america", "us ", " usa"],
            "uk": [".uk", "united kingdom", "britain", "uk "],
            "europe": [".eu", ".de", ".fr", "european", "germany", "france"],
            "asia": [".cn", ".jp", ".in", "china", "japan", "india", "asia"],
            "global": ["international", "global", "worldwide", "world "]
        }
        
        geographic_coverage = defaultdict(int)
        
        for result in results:
            text = f"{result.domain} {result.title} {result.snippet}".lower()
            
            for region, indicators in geographic_indicators.items():
                for indicator in indicators:
                    if indicator in text:
                        geographic_coverage[region] += 1
                        break
        
        return {
            "geographic_regions": dict(geographic_coverage),
            "unique_regions": len(geographic_coverage),
            "has_international_coverage": len(geographic_coverage) >= 3
        }
    
    def _detect_bias_patterns(self, results: List[SearchResult]) -> List[str]:
        """Detect potential bias patterns in results"""
        bias_patterns = []

        if not results:
            return bias_patterns  # No results = no bias patterns to detect

        # Political bias detection logic
        political_terms = {
            "left": ["liberal", "progressive", "democrat"],
            "right": ["conservative", "republican", "right-wing"],
            "center": ["moderate", "centrist", "bipartisan"]
        }

        political_counts = defaultdict(int)
        for result in results:
            text = f"{result.title} {result.snippet}".lower()
            for leaning, terms in political_terms.items():
                for term in terms:
                    if term in text:
                        political_counts[leaning] += 1

        if political_counts:
            total_political = sum(political_counts.values())
            for leaning, count in political_counts.items():
                if total_political > 0 and count / total_political > 0.7:
                    bias_patterns.append(f"Heavy {leaning}-leaning political bias detected")

        # Commercial bias
        commercial_terms = ["buy", "purchase", "sale", "discount", "offer", "deal"]
        commercial_count = sum(
            1 for r in results 
            if any(term in f"{r.title} {r.snippet}".lower() for term in commercial_terms)
        )
        if len(results) > 0 and commercial_count / len(results) > 0.5:
            bias_patterns.append("High commercial content bias")

        # Author bias
        authors = [r.author for r in results if r.author]
        if authors:
            author_counts = Counter(authors)
            max_author_count = max(author_counts.values())
            if max_author_count / len(authors) > 0.3:
                bias_patterns.append("Single author over-representation")

        return bias_patterns

    
    def _calculate_balance_score(self, distribution: Dict[str, float]) -> float:
        """Calculate balance score based on distribution entropy"""
        if not distribution:
            return 0.0
        
        # Calculate entropy
        entropy = 0.0
        for prob in distribution.values():
            if prob > 0:
                entropy -= prob * np.log2(prob)
        
        # Normalize by maximum possible entropy
        max_entropy = np.log2(len(distribution))
        
        return entropy / max_entropy if max_entropy > 0 else 0.0
    
    def _calculate_temporal_balance(self, categories: Dict[str, int]) -> float:
        """Calculate temporal balance score"""
        total = sum(categories.values())
        if total == 0:
            return 0.0
        
        # Ideal distribution: some recent, some historical
        ideal = {
            "last_week": 0.2,
            "last_month": 0.3,
            "last_quarter": 0.2,
            "last_year": 0.2,
            "older": 0.1
        }
        
        # Calculate deviation from ideal
        deviation = 0.0
        for category, ideal_prop in ideal.items():
            actual_prop = categories[category] / total
            deviation += abs(actual_prop - ideal_prop)
        
        # Convert to score (0-1, where 1 is perfect balance)
        return max(0.0, 1.0 - deviation / 2.0)
    
    def _calculate_overall_diversity_score(self, evaluation: Dict) -> float:
        """Calculate weighted overall diversity score"""
        scores = {
            "source": 1.0 if evaluation["source_diversity"]["passes_diversity_threshold"] else 0.5,
            "topic": min(1.0, evaluation["topical_diversity"]["topic_entropy"] / 2.0),
            "perspective": evaluation["perspective_diversity"]["balance_score"],
            "temporal": evaluation["temporal_diversity"]["temporal_balance"],
            "geographic": 1.0 if evaluation["geographic_diversity"]["has_international_coverage"] else 0.5
        }
        
        weights = {
            "source": 0.3,
            "topic": 0.2,
            "perspective": 0.2,
            "temporal": 0.2,
            "geographic": 0.1
        }
        
        overall = sum(scores[key] * weights[key] for key in scores)
        return overall
    
    def _generate_diversity_recommendations(self, evaluation: Dict) -> List[str]:
        """Generate actionable recommendations for improving diversity"""
        recommendations = []
        
        # Source diversity recommendations
        if not evaluation["source_diversity"]["passes_diversity_threshold"]:
            if evaluation["source_diversity"]["unique_domains"] < self.min_sources:
                recommendations.append(
                    f"Increase source diversity: Only {evaluation['source_diversity']['unique_domains']} unique domains found. "
                    f"Target at least {self.min_sources} different sources."
                )
            
            if evaluation["source_diversity"]["over_represented_domains"]:
                recommendations.append(
                    f"Reduce reliance on: {', '.join(evaluation['source_diversity']['over_represented_domains'])}"
                )
        
        # Perspective diversity recommendations
        if evaluation["perspective_diversity"]["unique_perspectives"] < 3:
            recommendations.append(
                "Limited perspective diversity detected. Consider including more viewpoints."
            )
        
        if evaluation["perspective_diversity"]["bias_indicators"]:
            recommendations.append(
                f"Address potential biases: {'; '.join(evaluation['perspective_diversity']['bias_indicators'])}"
            )
        
        # Temporal diversity recommendations
        if not evaluation["temporal_diversity"]["has_recent_content"]:
            recommendations.append("No recent content found. Consider adding current sources.")
        
        if not evaluation["temporal_diversity"]["has_historical_context"]:
            recommendations.append("Missing historical context. Consider adding background sources.")
        
        # Geographic diversity recommendations
        if not evaluation["geographic_diversity"]["has_international_coverage"]:
            recommendations.append("Limited geographic coverage. Consider international sources.")
        
        return recommendations
    
    def _load_perspective_keywords(self) -> Dict[str, List[str]]:
        """Load keywords indicating different perspectives"""
        return {
            "research": ["study", "research", "paper", "journal", "findings", "evidence"],
            "expert": ["expert", "professor", "analyst", "specialist", "researcher"],
            "industry": ["industry", "business", "market", "company", "corporate"],
            "government": ["government", "policy", "regulation", "official", "federal"],
            "advocacy": ["advocate", "campaign", "petition", "movement", "activist"],
            "user": ["review", "experience", "testimonial", "user", "customer"],
            "news": ["breaking", "report", "journalist", "press", "media"],
            "academic": ["academic", "university", "scholarly", "peer-reviewed", "thesis"]
        }
    
    def _extract_date_from_url_or_content(self, result: SearchResult) -> Optional[datetime]:
        """Extract date from URL or content text for better temporal analysis"""
        from dateutil import parser
        
        # Check URL patterns first - these are often most reliable
        url_patterns = [
            r'/(\d{4})/(\d{1,2})/(\d{1,2})/',  # /2023/11/06/
            r'/(\d{4})-(\d{1,2})-(\d{1,2})',   # /2023-11-06
            r'/(\d{4})(\d{2})(\d{2})/',        # /20231106/
        ]
        
        for pattern in url_patterns:
            match = re.search(pattern, result.url)
            if match:
                try:
                    year, month, day = int(match.group(1)), int(match.group(2)), int(match.group(3))
                    if 1900 <= year <= datetime.now().year + 1 and 1 <= month <= 12 and 1 <= day <= 31:
                        return datetime(year, month, day)
                except (ValueError, IndexError):
                    continue
        
        # Check content for date patterns
        text = f"{result.title} {result.snippet}"
        date_patterns = [
            r'\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+(\d{4})\b',
            r'\b(\d{1,2})/(\d{1,2})/(\d{4})\b',  # MM/DD/YYYY
            r'\b(\d{4})-(\d{1,2})-(\d{1,2})\b',  # YYYY-MM-DD
            r'\b(\d{1,2})-(\d{1,2})-(\d{4})\b',  # MM-DD-YYYY
            r'\b(\d{2,4})\b',  # Just year as fallback
        ]
        
        now = datetime.now()
        for pattern in date_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            for match in matches:
                try:
                    if isinstance(match, tuple):
                        if len(match) == 2:  # Month name + year
                            month_name, year = match[0], int(match[1])
                            month_num = {
                                'january': 1, 'february': 2, 'march': 3, 'april': 4,
                                'may': 5, 'june': 6, 'july': 7, 'august': 8,
                                'september': 9, 'october': 10, 'november': 11, 'december': 12
                            }.get(month_name.lower())
                            if month_num and 1900 <= year <= now.year + 1:
                                return datetime(year, month_num, 1)
                        elif len(match) == 3:  # MM/DD/YYYY or similar
                            parts = [int(m) for m in match if m.isdigit()]
                            if len(parts) == 3:
                                # Try different date orders
                                for year, month, day in [(parts[2], parts[0], parts[1]), (parts[0], parts[1], parts[2])]:
                                    if 1900 <= year <= now.year + 1 and 1 <= month <= 12 and 1 <= day <= 31:
                                        return datetime(year, month, day)
                    elif len(match) == 4 and match.isdigit():  # Year only
                        year = int(match)
                        if 2000 <= year <= now.year + 1:  # Only recent years for Forbes-style content
                            return datetime(year, 6, 15)  # Mid-year estimate
                except (ValueError, AttributeError):
                    continue
        
        return None
