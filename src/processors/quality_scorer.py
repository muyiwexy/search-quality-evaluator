from dataclasses import dataclass
from datetime import datetime, timedelta
import re
from typing import List, Dict, Optional
import langdetect

from src.collectors.unified_collector import SearchResult

@dataclass
class QualityCriteria:
    """Define quality thresholds for your AI use case"""
    min_relevance_score: float = 0.7
    max_age_days: int = 30  # For time-sensitive queries
    required_source_authority: List[str] = None  # Trusted domains
    min_diversity_sources: int = 3
    language_requirements: List[str] = None
    
    def __post_init__(self):
        if self.required_source_authority is None:
            self.required_source_authority = []
        if self.language_requirements is None:
            self.language_requirements = ["en"]

class FreshnessAndQualityScorer:
    def __init__(self, quality_criteria: QualityCriteria):
        self.criteria = quality_criteria
        self.current_date = datetime.now()
        
    def score_results(self, results: List[SearchResult]) -> List[Dict]:
        """Score results based on freshness and quality metrics"""
        scored_results = []
       
        for i, result in enumerate(results):
            # DEBUG
            print(f"\nScoring result {i+1}: {result.title[:50]}...")
            print(f"  Has snippet: {bool(result.snippet)}")
            print(f"  Snippet length: {len(result.snippet)}")
            print(f"  Has content: {bool(result.content)}")
            scores = {
                "result": result,
                "freshness_score": self._calculate_freshness_score(result),
                "language_score": self._calculate_language_score(result),
                "content_quality_score": self._calculate_content_quality_score(result),
                "relevance_indicators": self._extract_relevance_indicators(result),
                "should_filter": False
            }
            
            # Calculate composite score
            scores["composite_score"] = self._calculate_composite_score(scores)
            
            # Determine if result should be filtered
            scores["should_filter"] = self._should_filter_result(scores)
            
            scored_results.append(scores)
        
        return scored_results
    
    def _calculate_freshness_score(self, result: SearchResult) -> float:
        """Calculate freshness score with decay function"""
        # Try multiple date sources
        
        date = result.published_date or self._extract_date_from_content(result)
        if not date:
            # No date found - check URL for date patterns
            date = self._extract_date_from_url(result.url)
        
        if not date:
            # Use retrieval timestamp with penalty
            date = result.timestamp_retrieved
            base_score = 0.5  # Penalty for unknown publish date
        else:
            base_score = 1.0
        
        # Calculate age in days
        age_days = (self.current_date - date).days
        
        # Apply exponential decay based on use case requirements
        if age_days <= 1:
            decay_factor = 1.0
        elif age_days <= 7:
            decay_factor = 0.9
        elif age_days <= 30:
            decay_factor = 0.7
        elif age_days <= 90:
            decay_factor = 0.5
        elif age_days <= 365:
            decay_factor = 0.3
        else:
            decay_factor = 0.1
        
        # Adjust decay based on query type
        if self._is_evergreen_content(result):
            decay_factor = min(1.0, decay_factor * 1.5)
        
        return base_score * decay_factor
    
    def _calculate_language_score(self, result: SearchResult) -> float:
        """Score based on language detection and requirements"""
        try:
            # Detect language from content
            text = f"{result.title} {result.snippet} {result.content or ''}"
            detected_lang = langdetect.detect(text)
            
            # Check if detected language matches requirements
            if detected_lang in self.criteria.language_requirements:
                return 1.0
            else:
                # Partial score for wrong language but potentially useful
                return 0.3
        except:
            # Unable to detect language
            return 0.5
    
    def _calculate_content_quality_score(self, result: SearchResult) -> float:
        """Assess content quality based on multiple signals"""
        score = 0.0
        
        print(f"Scoring {result.url}:")
        print(f"  Title length: {len(result.title)}")
        print(f"  Snippet length: {len(result.snippet)}")
        print(f"  Has content: {result.content is not None}")
        
        # Filter out UI/navigation elements from snippets
        snippet = self._clean_snippet(result.snippet)
        content = result.content or snippet
        
        # Length and completeness (adjusted for cleaned content)
        content_length = len(content)
        if content_length > 500:
            score += 0.3  # Increased from 0.2
        elif content_length > 200:
            score += 0.2  # Increased from 0.1
        elif content_length > 100:
            score += 0.1  # New tier for mid-length content
        
        # Enhanced quality indicators for healthcare content
        quality_indicators = [
            # Research and evidence
            r'\b(?:research|study|clinical trial|meta-analysis|systematic review|peer-reviewed)\b',
            r'\b(?:according to|based on|found that|showed that|demonstrated|concluded)\b',
            r'\b(?:evidence|findings|results|outcomes|efficacy|effectiveness)\b',
            
            # Authority and expertise
            r'\b(?:expert|professor|researcher|analyst|physician|doctor|MD|PhD)\b',
            r'\b(?:hospital|medical center|university|institute|clinic)\b',
            r'\b(?:FDA|WHO|CDC|NIH|published in|journal)\b',
            
            # Data and statistics
            r'\b\d+\.?\d*%\b',  # Percentages
            r'\b\d{4}\b',  # Years (citations)
            r'\b(?:patients?|participants?|subjects?)\s+\(n\s*=\s*\d+\)',  # Sample sizes
            r'\b(?:significant|p\s*<|confidence interval|CI)\b',  # Statistical terms
            
            # Healthcare-specific quality markers
            r'\b(?:diagnosis|treatment|therapy|intervention|medication|drug)\b',
            r'\b(?:symptoms|side effects|adverse events|contraindications)\b',
            r'\b(?:FDA approved|clinical guidelines|best practices|standard of care)\b',
            r'\b(?:artificial intelligence|machine learning|AI|ML|algorithm)\b'  # AI-specific for the query
        ]
        
        text = f"{result.title} {snippet} {result.content or ''}"
        
        # Count quality indicators with weighted scoring
        indicators_found = 0
        for pattern in quality_indicators:
            if re.search(pattern, text, re.IGNORECASE):
                indicators_found += 1
        
        # Improved scoring with better calibration
        if indicators_found >= 6:
            score += 0.5  # Highly authoritative content
        elif indicators_found >= 4:
            score += 0.4  # Very good quality content  
        elif indicators_found >= 3:
            score += 0.3  # Good quality content
        elif indicators_found >= 2:
            score += 0.2  # Decent quality
        elif indicators_found >= 1:
            score += 0.15  # Some quality indicators
        
        # Enhanced low-quality indicators
        low_quality_indicators = [
            # Spam/commercial
            r'\b(?:click here|buy now|limited time|act now|order now|free trial)\b',
            r'\b(?:viagra|casino|loan|forex|bitcoin|crypto)\b',
            r'\b(?:make money|get rich|lose weight fast|miracle cure)\b',
            
            # Poor formatting
            r'[!?]{3,}',  # Excessive punctuation
            r'[A-Z]{5,}',  # Excessive capitals
            r'\b(?:URGENT|BREAKING|SHOCKING|AMAZING)\b',
            
            # Misleading health claims
            r'\b(?:cure cancer|miracle drug|instant results|guaranteed)\b',
            r'\b(?:doctors hate|secret|conspiracy|big pharma)\b'
        ]
        
        # Penalize low-quality indicators more heavily
        low_quality_count = 0
        for pattern in low_quality_indicators:
            if re.search(pattern, text, re.IGNORECASE):
                low_quality_count += 1
        
        # Progressive penalties for low-quality content
        if low_quality_count >= 3:
            score -= 0.5  # Very low quality
        elif low_quality_count >= 2:
            score -= 0.3  # Poor quality
        elif low_quality_count >= 1:
            score -= 0.15  # Some quality issues
        
        # Enhanced authority bonus with healthcare-specific domains
        authoritative_domains = set(self.criteria.required_source_authority or []) | {
            # Government health agencies
            'nih.gov', 'cdc.gov', 'fda.gov', 'who.int', 'health.gov',
            'cms.gov', 'hhs.gov', 'healthdata.gov',
            
            # Medical institutions and databases
            'ncbi.nlm.nih.gov', 'pmc.ncbi.nlm.nih.gov', 'pubmed.ncbi.nlm.nih.gov',
            'mayoclinic.org', 'clevelandclinic.org', 'hopkinsmedicine.org',
            'webmd.com', 'medlineplus.gov', 'healthline.com',
            
            # Medical journals and publications
            'nejm.org', 'thelancet.com', 'bmj.com', 'jamanetwork.com',
            'nature.com', 'sciencedirect.com', 'springer.com',
            
            # Healthcare technology and AI
            'himss.org', 'healthitanalytics.com', 'mobihealthnews.com',
            'healthcareitnews.com', 'hl7.org',
            
            # Professional organizations
            'ama-assn.org', 'aafp.org', 'acep.org', 'acc.org',
            
            # International health organizations
            'health.ec.europa.eu', 'canada.ca', 'nhs.uk'
        }
        
        # Check for domain matches (including subdomains)
        domain_bonus = 0
        for auth_domain in authoritative_domains:
            if auth_domain in result.domain:
                if 'gov' in auth_domain or 'nih' in auth_domain or 'who' in auth_domain:
                    domain_bonus = 0.4  # Government/international orgs get highest bonus
                elif any(journal in auth_domain for journal in ['nejm', 'lancet', 'bmj', 'jama', 'nature']):
                    domain_bonus = 0.35  # Medical journals
                elif any(clinic in auth_domain for clinic in ['mayo', 'cleveland', 'hopkins']):
                    domain_bonus = 0.3  # Major medical centers
                else:
                    domain_bonus = 0.25  # Other authoritative sources
                break
        
        score += domain_bonus
        print(f"  Final score: {score}")
        # Normalize score to 0-1 range and adjust for better distribution
        normalized_score = max(0.0, min(1.0, score))
        
        # Apply sigmoid-like transformation for better score distribution
        # This prevents clustering around 0.45-0.55
        if normalized_score > 0.5:
            adjusted_score = 0.5 + (normalized_score - 0.5) * 1.2
        else:
            adjusted_score = normalized_score * 0.8
            
        return max(0.0, min(1.0, adjusted_score))
    
    def _extract_relevance_indicators(self, result: SearchResult) -> Dict[str, bool]:
        """Extract specific relevance indicators for filtering"""
        text = f"{result.title} {result.snippet} {result.content or ''}".lower()
        
        indicators = {
            "has_author": result.author is not None,
            "has_date": result.published_date is not None,
            "has_citations": bool(re.search(r'\[\d+\]|\(\d{4}\)', text)),
            "has_data": bool(re.search(r'\b\d+\.?\d*\s*(?:%|percent|million|billion)\b', text)),
            "is_opinion": bool(re.search(r'\b(?:opinion|editorial|commentary|blog)\b', text)),
            "is_academic": bool(re.search(r'\b(?:journal|doi|peer.review|abstract)\b', text)),
            "has_update_marker": bool(re.search(r'\b(?:updated|revised|correction|breaking)\b', text))
        }
        
        return indicators
    
    def _should_filter_result(self, scores: Dict) -> bool:
        """Determine if result should be filtered based on quality criteria"""
        # Hard filters - relaxed thresholds
        if scores["language_score"] < 0.3:
            return True
        
        if scores["content_quality_score"] < 0.1:
            return True
        
        if scores["freshness_score"] < 0.05 and not scores["relevance_indicators"]["is_academic"]:
            return True
        
        # Composite score threshold - more permissive
        if scores["composite_score"] < 0.25:
            return True
        
        return False
    
    def _calculate_composite_score(self, scores: Dict) -> float:
        """Calculate weighted composite score"""
        weights = {
            "freshness": 0.3,
            "language": 0.2,
            "content_quality": 0.4,
            "relevance_bonus": 0.1
        }
        
        relevance_bonus = sum([
            0.02 * scores["relevance_indicators"]["has_author"],
            0.02 * scores["relevance_indicators"]["has_date"],
            0.03 * scores["relevance_indicators"]["has_citations"],
            0.03 * scores["relevance_indicators"]["has_data"]
        ])
        
        composite = (
            weights["freshness"] * scores["freshness_score"] +
            weights["language"] * scores["language_score"] +
            weights["content_quality"] * scores["content_quality_score"] +
            weights["relevance_bonus"] * relevance_bonus
        )
        
        return min(1.0, composite)
    
    def _extract_date_from_content(self, result: SearchResult) -> Optional[datetime]:
        """Extract date from content using comprehensive regex patterns"""
        import dateutil.parser
        
        text = f"{result.title} {result.snippet} {result.content or ''}"
        
        # Enhanced date patterns with more formats
        date_patterns = [
            # Standard formats
            r'\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b',
            r'\b(\d{4}-\d{2}-\d{2})\b',
            r'\b(\d{4}/\d{2}/\d{2})\b',
            
            # Written formats
            r'\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}\b',
            r'\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[.]?\s+\d{1,2},?\s+\d{4}\b',
            r'\b\d{1,2}\s+(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}\b',
            
            # Publication-specific patterns
            r'Published:?\s*([\w\s,]+\d{4})',
            r'Updated:?\s*([\w\s,]+\d{4})',
            r'Last modified:?\s*([\w\s,]+\d{4})',
            r'Posted:?\s*([\w\s,]+\d{4})',
            r'(\d{4})\s*©',  # Copyright year
            
            # URL-based date patterns (more aggressive extraction)
            r'/(\d{4})/(\d{1,2})/(\d{1,2})/',  # /2023/11/06/
            r'/(\d{4})-(\d{1,2})-(\d{1,2})',   # /2023-11-06
            r'(\d{4})/(\d{1,2})/(\d{1,2})',    # 2023/11/06 anywhere in text
            
            # More flexible date formats
            r'\b(\d{4})/(\d{1,2})/(\d{1,2})\b',
            r'\b(\d{1,2})/(\d{1,2})/(\d{4})\b',
            r'\b(\d{1,2})-(\d{1,2})-(\d{4})\b',
            
            # Relative dates
            r'\b(yesterday|today|last week|last month|this week|this month)\b',
            r'\b(\d+)\s+(days?|weeks?|months?)\s+ago\b',
            r'\b(\d{4})\s*$'  # Standalone year at end
        ]
        
        for pattern in date_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            for match in matches:
                try:
                    if isinstance(match, tuple):
                        # Handle tuples from groups - check for URL date patterns first
                        if len(match) == 3 and all(m.isdigit() for m in match):
                            try:
                                year, month, day = int(match[0]), int(match[1]), int(match[2])
                                # Handle different date orders
                                if year > 1900 and month <= 12 and day <= 31:
                                    parsed_date = datetime(year, month, day)
                                elif match[2].isdigit() and int(match[2]) > 1900:  # M/D/YYYY format
                                    year, month, day = int(match[2]), int(match[0]), int(match[1])
                                    if month <= 12 and day <= 31:
                                        parsed_date = datetime(year, month, day)
                                    else:
                                        continue
                                else:
                                    continue
                                    
                                if (self.current_date - timedelta(days=3650)) <= parsed_date <= (self.current_date + timedelta(days=365)):
                                    return parsed_date
                            except ValueError:
                                continue
                        match_str = match[0] if match else str(match)
                    else:
                        match_str = str(match)
                    
                    # Handle relative dates
                    if match_str.lower() == "yesterday":
                        return self.current_date - timedelta(days=1)
                    elif match_str.lower() == "today":
                        return self.current_date
                    elif match_str.lower() in ["last week", "this week"]:
                        return self.current_date - timedelta(days=7)
                    elif match_str.lower() in ["last month", "this month"]:
                        return self.current_date - timedelta(days=30)
                    elif "ago" in match_str.lower():
                        # Parse "X days/weeks/months ago"
                        num_match = re.search(r'(\d+)', match_str)
                        if num_match:
                            num = int(num_match.group(1))
                            if 'day' in match_str:
                                return self.current_date - timedelta(days=num)
                            elif 'week' in match_str:
                                return self.current_date - timedelta(weeks=num)
                            elif 'month' in match_str:
                                return self.current_date - timedelta(days=num*30)
                    elif re.match(r'^\d{4}$', match_str):
                        # Standalone year - assume middle of year
                        return datetime(int(match_str), 6, 15)
                    else:
                        # Try parsing with dateutil
                        parsed_date = dateutil.parser.parse(match_str, fuzzy=True)
                        # Only accept dates from the last 10 years to current + 1 year
                        if (self.current_date - timedelta(days=3650)) <= parsed_date <= (self.current_date + timedelta(days=365)):
                            return parsed_date
                except:
                    continue
        
        return None
    
    def _extract_date_from_url(self, url: str) -> Optional[datetime]:
        """Extract date from URL structure"""
        # Common URL date patterns
        patterns = [
            r'/(\d{4})/(\d{2})/(\d{2})/',  # /2024/03/15/
            r'/(\d{4})-(\d{2})-(\d{2})',   # /2024-03-15
            r'/(\d{8})/',                   # /20240315/
        ]
        
        for pattern in patterns:
            match = re.search(pattern, url)
            if match:
                try:
                    if len(match.groups()) == 3:
                        year, month, day = match.groups()
                        return datetime(int(year), int(month), int(day))
                    elif len(match.groups()) == 1:
                        date_str = match.group(1)
                        return datetime.strptime(date_str, '%Y%m%d')
                except:
                    continue
        
        return None
    
    def _clean_snippet(self, snippet: str) -> str:
        """Remove navigation/UI elements from snippets"""
        if not snippet:
            return snippet
            
        # Common UI/navigation patterns to remove
        ui_patterns = [
            # Navigation elements
            r'\*\s*\[.*?\]\(.*?\)',  # Markdown links
            r'\*\s*[A-Z][a-z]+\s*\*',  # Bold navigation items
            r'Home\s*\|\s*About\s*\|.*',  # Breadcrumb navigation
            r'Skip to main content',
            r'Toggle navigation',
            r'Menu.*?(?:\n|$)',
            
            # Footer/header elements
            r'Copyright\s*©.*',
            r'All rights reserved.*',
            r'Privacy Policy.*',
            r'Terms of Service.*',
            r'Cookie Policy.*',
            
            # Common website UI text
            r'Image \d+:.*?(?:\n|$)',
            r'requires cookies for authentication.*',
            r'JavaScript.*?(?:enabled|disabled).*',
            r'This website uses cookies.*',
            
            # Empty or minimal content indicators
            r'^\s*[\*\-\|]+\s*$',  # Lines with just symbols
            r'^\s*…\s*$',  # Ellipsis only
        ]
        
        cleaned = snippet
        for pattern in ui_patterns:
            cleaned = re.sub(pattern, ' ', cleaned, flags=re.IGNORECASE | re.MULTILINE)
        
        # Clean up extra whitespace
        cleaned = re.sub(r'\s+', ' ', cleaned).strip()
        
        # If snippet is too short after cleaning, return original
        if len(cleaned) < 20 and len(snippet) > 50:
            return snippet
            
        return cleaned
    
    def _is_evergreen_content(self, result: SearchResult) -> bool:
        """Detect if content is evergreen (less time-sensitive)"""
        # Healthcare domains that typically have lasting value
        healthcare_domains = [
            "nih.gov", "pmc.ncbi.nlm.nih.gov", "biomedcentral.com", "himss.org",
            "who.int", "cdc.gov", "fda.gov", "mayoclinic.org", "webmd.com",
            "medlineplus.gov", "healthline.com"
        ]
        
        if any(domain in result.domain for domain in healthcare_domains):
            return True
        
        # Content type indicators for evergreen content
        evergreen_indicators = [
            r'\b(?:guide|tutorial|how.to|introduction|basics|fundamentals)\b',
            r'\b(?:definition|what is|explained|understanding)\b',
            r'\b(?:best practices|principles|concepts|overview)\b',
            r'\b(?:comprehensive|complete|ultimate|definitive)\b',
            # Healthcare-specific evergreen content
            r'\b(?:anatomy|physiology|pathology|pharmacology)\b',
            r'\b(?:medical terminology|healthcare basics|clinical guidelines)\b'
        ]
        
        text = f"{result.title} {result.snippet}".lower()
        for pattern in evergreen_indicators:
            if re.search(pattern, text):
                return True
        
        return False
