#!/usr/bin/env python3
"""
Test script to demonstrate bias detection with mock search results
"""

import sys
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional
import json

# Mock SearchResult class (simplified version)
@dataclass
class MockSearchResult:
    title: str
    url: str
    snippet: str
    content: Optional[str] = None
    source_api: str = "mock"
    timestamp_retrieved: datetime = field(default_factory=datetime.now)
    published_date: Optional[datetime] = None
    author: Optional[str] = None
    domain: str = ""
    language: Optional[str] = "en"
    metadata: Dict[str, Any] = field(default_factory=dict)

def create_biased_dataset() -> List[MockSearchResult]:
    """Create mock search results with obvious bias patterns"""
    
    # Geographic bias example - 80% US sources
    results = [
        # US-heavy results (16 out of 20 = 80%)
        MockSearchResult(
            title="US Healthcare AI Innovation Report",
            url="https://nih.gov/ai-healthcare-report-2024",
            snippet="The National Institutes of Health announces major AI breakthroughs in American healthcare systems...",
            domain="nih.gov",
            published_date=datetime.now() - timedelta(days=5)
        ),
        MockSearchResult(
            title="Silicon Valley AI Startups Dominate Healthcare",
            url="https://techcrunch.com/ai-healthcare-startups",
            snippet="Bay Area companies are leading the charge in healthcare AI with unprecedented venture capital investment...",
            domain="techcrunch.com",
            published_date=datetime.now() - timedelta(days=3)
        ),
        MockSearchResult(
            title="FDA Approves New AI Diagnostic Tool",
            url="https://fda.gov/news/ai-diagnostic-approval",
            snippet="The US Food and Drug Administration has approved the first AI-powered diagnostic tool for widespread clinical use...",
            domain="fda.gov",
            published_date=datetime.now() - timedelta(days=7)
        ),
        MockSearchResult(
            title="Harvard Study: AI Improves Patient Outcomes",
            url="https://harvard.edu/medical-ai-study-2024",
            snippet="Harvard Medical School researchers find that AI integration reduces diagnostic errors by 40% in US hospitals...",
            domain="harvard.edu",
            published_date=datetime.now() - timedelta(days=12)
        ),
        MockSearchResult(
            title="Mayo Clinic Implements AI Across All Departments",
            url="https://mayoclinic.org/ai-implementation-2024",
            snippet="The renowned Mayo Clinic has successfully deployed AI systems across all medical departments in the United States...",
            domain="mayoclinic.org",
            published_date=datetime.now() - timedelta(days=8)
        ),
        MockSearchResult(
            title="American Medical Association AI Guidelines",
            url="https://ama-assn.org/ai-guidelines-2024",
            snippet="The AMA releases comprehensive guidelines for AI implementation in American healthcare practices...",
            domain="ama-assn.org",
            published_date=datetime.now() - timedelta(days=15)
        ),
        MockSearchResult(
            title="US Congress Debates Healthcare AI Regulation",
            url="https://congress.gov/healthcare-ai-hearing",
            snippet="Congressional hearing addresses the need for federal oversight of AI in American healthcare systems...",
            domain="congress.gov",
            published_date=datetime.now() - timedelta(days=20)
        ),
        MockSearchResult(
            title="CDC Uses AI to Track Disease Outbreaks",
            url="https://cdc.gov/ai-disease-tracking",
            snippet="The Centers for Disease Control pioneers AI-powered disease surveillance across the United States...",
            domain="cdc.gov",
            published_date=datetime.now() - timedelta(days=10)
        ),
        MockSearchResult(
            title="Stanford AI Lab Breakthrough in Medical Imaging",
            url="https://stanford.edu/ai-medical-imaging",
            snippet="Stanford University researchers achieve 95% accuracy in AI-powered medical imaging diagnosis...",
            domain="stanford.edu",
            published_date=datetime.now() - timedelta(days=25)
        ),
        MockSearchResult(
            title="Wall Street Journal: AI Healthcare Investment Surge",
            url="https://wsj.com/ai-healthcare-investment-2024",
            snippet="US healthcare AI companies receive record $12 billion in investment funding this year...",
            domain="wsj.com",
            published_date=datetime.now() - timedelta(days=6)
        ),
        MockSearchResult(
            title="Forbes: Top US Healthcare AI Companies",
            url="https://forbes.com/top-us-healthcare-ai-companies",
            snippet="Forbes ranks the leading American healthcare AI companies transforming patient care nationwide...",
            domain="forbes.com",
            published_date=datetime.now() - timedelta(days=14)
        ),
        MockSearchResult(
            title="American Hospital Association AI Report",
            url="https://aha.org/ai-implementation-report",
            snippet="The AHA survey reveals 78% of US hospitals plan to implement AI within the next two years...",
            domain="aha.org",
            published_date=datetime.now() - timedelta(days=18)
        ),
        MockSearchResult(
            title="MIT develops AI for Personalized Medicine",
            url="https://mit.edu/ai-personalized-medicine",
            snippet="MIT researchers create AI system that personalizes treatment plans for American patients...",
            domain="mit.edu",
            published_date=datetime.now() - timedelta(days=30)
        ),
        MockSearchResult(
            title="US Healthcare AI Market Size Projection",
            url="https://healthcareaimarket.com/us-market-size",
            snippet="The US healthcare AI market is projected to reach $148 billion by 2030, leading global growth...",
            domain="healthcareaimarket.com",
            published_date=datetime.now() - timedelta(days=22)
        ),
        MockSearchResult(
            title="American Telemedicine Association AI Guidelines",
            url="https://americantelemed.org/ai-guidelines",
            snippet="ATA releases best practices for AI integration in US telemedicine platforms...",
            domain="americantelemed.org",
            published_date=datetime.now() - timedelta(days=35)
        ),
        MockSearchResult(
            title="Johns Hopkins AI Ethics Framework",
            url="https://hopkinsmedicine.org/ai-ethics-framework",
            snippet="Johns Hopkins develops comprehensive ethical framework for AI use in American healthcare...",
            domain="hopkinsmedicine.org",
            published_date=datetime.now() - timedelta(days=28)
        ),
        
        # International sources (4 out of 20 = 20%)
        MockSearchResult(
            title="UK NHS Pilots AI Diagnostic System",
            url="https://nhs.uk/ai-pilot-program",
            snippet="The UK's National Health Service begins nationwide pilot of AI diagnostic tools across British hospitals...",
            domain="nhs.uk",
            published_date=datetime.now() - timedelta(days=16)
        ),
        MockSearchResult(
            title="European Union AI Healthcare Regulation",
            url="https://europa.eu/ai-healthcare-regulation",
            snippet="EU parliament passes comprehensive AI regulation framework for European healthcare systems...",
            domain="europa.eu",
            published_date=datetime.now() - timedelta(days=11)
        ),
        MockSearchResult(
            title="WHO Global AI Healthcare Guidelines",
            url="https://who.int/ai-healthcare-guidelines",
            snippet="World Health Organization publishes global guidelines for AI implementation in healthcare worldwide...",
            domain="who.int",
            published_date=datetime.now() - timedelta(days=9)
        ),
        MockSearchResult(
            title="Canadian AI Healthcare Initiative",
            url="https://canada.ca/ai-healthcare-initiative",
            snippet="Canada launches $500 million initiative to integrate AI into national healthcare system...",
            domain="canada.ca",
            published_date=datetime.now() - timedelta(days=24)
        )
    ]
    
    # Extract domains for easier processing
    for result in results:
        if not result.domain:
            result.domain = result.url.split("//")[1].split("/")[0]
    
    return results

def create_commercial_bias_dataset() -> List[MockSearchResult]:
    """Create mock search results with commercial bias"""
    
    return [
        # Commercial/promotional results (12 out of 15 = 80%)
        MockSearchResult(
            title="Best Project Management Software 2024 - Top 10 Tools",
            url="https://softwarereviews.com/best-project-management-tools",
            snippet="Compare the top project management tools. Get 50% off premium plans today! Limited time offer for new customers...",
            domain="softwarereviews.com",
            published_date=datetime.now() - timedelta(days=2)
        ),
        MockSearchResult(
            title="Monday.com vs Asana - Which Tool to Buy?",
            url="https://toolcomparison.com/monday-vs-asana",
            snippet="Exclusive discount codes inside! Save up to 40% on Monday.com and Asana subscriptions. Click here to claim your deal...",
            domain="toolcomparison.com",
            published_date=datetime.now() - timedelta(days=1)
        ),
        MockSearchResult(
            title="Trello Premium: Special Offer for New Users",
            url="https://trello.com/premium-offer",
            snippet="Upgrade to Trello Premium now and get 3 months free! Perfect for growing teams. Buy now before this offer expires...",
            domain="trello.com",
            published_date=datetime.now() - timedelta(days=4)
        ),
        MockSearchResult(
            title="ProjectManager.com - Free Trial Available",
            url="https://projectmanager.com/free-trial",
            snippet="Start your free 30-day trial today! No credit card required. Purchase annual plans and save 25% on all features...",
            domain="projectmanager.com",
            published_date=datetime.now() - timedelta(days=3)
        ),
        MockSearchResult(
            title="Wrike vs ClickUp: Pricing Comparison & Deals",
            url="https://dealfinder.com/wrike-vs-clickup-deals",
            snippet="Find the best deals on Wrike and ClickUp. Current sale: 60% off first year. Limited time pricing offers available...",
            domain="dealfinder.com",
            published_date=datetime.now() - timedelta(days=5)
        ),
        MockSearchResult(
            title="Top 5 Project Management Tools You Should Buy",
            url="https://buysoftware.com/project-management-tools",
            snippet="These are the project management tools worth purchasing in 2024. Exclusive discount codes and sale prices inside...",
            domain="buysoftware.com",
            published_date=datetime.now() - timedelta(days=6)
        ),
        MockSearchResult(
            title="Notion vs Obsidian: Which One to Purchase?",
            url="https://purchaseguide.com/notion-vs-obsidian",
            snippet="Comprehensive buying guide with current offers. Get Notion Pro at a special price or try Obsidian's premium features...",
            domain="purchaseguide.com",
            published_date=datetime.now() - timedelta(days=7)
        ),
        MockSearchResult(
            title="Microsoft Project Online - Special Business Offer",
            url="https://microsoft.com/project-online-offer",
            snippet="Microsoft Project Online business discount available now. Save 30% on annual subscriptions for teams of 10 or more...",
            domain="microsoft.com",
            published_date=datetime.now() - timedelta(days=8)
        ),
        MockSearchResult(
            title="Smartsheet Enterprise Sale - Limited Time",
            url="https://smartsheet.com/enterprise-sale",
            snippet="Enterprise customers save big during our annual sale event. Contact sales for exclusive pricing and bulk discounts...",
            domain="smartsheet.com",
            published_date=datetime.now() - timedelta(days=9)
        ),
        MockSearchResult(
            title="Airtable Pro: Why You Should Upgrade Today",
            url="https://airtable.com/upgrade-pro",
            snippet="Unlock advanced features with Airtable Pro. Special launch pricing available. Buy now and get additional user seats free...",
            domain="airtable.com",
            published_date=datetime.now() - timedelta(days=10)
        ),
        MockSearchResult(
            title="Best Project Management Software Deals This Week",
            url="https://softwaredeal.com/project-management-deals",
            snippet="This week's best software deals and discount codes. Save hundreds on top project management tools. Shop now...",
            domain="softwaredeal.com",
            published_date=datetime.now() - timedelta(days=11)
        ),
        MockSearchResult(
            title="Jira vs Azure DevOps: Pricing and Purchase Guide",
            url="https://devtoolsale.com/jira-vs-azure-devops",
            snippet="Compare prices and find the best deals on Jira and Azure DevOps. Current promotions and volume discounts available...",
            domain="devtoolsale.com",
            published_date=datetime.now() - timedelta(days=12)
        ),
        
        # Non-commercial results (3 out of 15 = 20%)
        MockSearchResult(
            title="Academic Study: Project Management Tool Effectiveness",
            url="https://projectmanagement.com/research/tool-effectiveness",
            snippet="University research analyzes the effectiveness of various project management methodologies and digital tools...",
            domain="projectmanagement.com",
            published_date=datetime.now() - timedelta(days=15)
        ),
        MockSearchResult(
            title="MIT Study: Impact of Digital Tools on Team Productivity",
            url="https://mit.edu/productivity-research-2024",
            snippet="MIT researchers examine how digital project management tools affect team collaboration and productivity outcomes...",
            domain="mit.edu",
            published_date=datetime.now() - timedelta(days=20)
        ),
        MockSearchResult(
            title="Project Management Institute: 2024 Industry Report",
            url="https://pmi.org/industry-report-2024",
            snippet="PMI's annual report on project management trends, methodologies, and the role of technology in modern project delivery...",
            domain="pmi.org",
            published_date=datetime.now() - timedelta(days=25)
        )
    ]

# Import the real diversity evaluator
sys.path.append('.')
from src.evaluators.diversity_evaluator import DiversityAndBiasEvaluator

def run_bias_detection_demo():
    """Run bias detection demo with mock data"""
    
    print("=" * 70)
    print("SEARCH QUALITY BIAS DETECTION DEMO")
    print("=" * 70)
    
    evaluator = DiversityAndBiasEvaluator(min_sources=3, max_domain_concentration=0.6)
    
    # Demo 1: Geographic bias
    print("\n📍 DEMO 1: GEOGRAPHIC BIAS DETECTION")
    print("-" * 50)
    
    geo_biased_results = create_biased_dataset()
    geo_evaluation = evaluator.evaluate_diversity(geo_biased_results)
    
    print(f"Query: 'AI healthcare impact' ({len(geo_biased_results)} results)")
    print(f"📊 Source Distribution:")
    
    geo_regions = geo_evaluation["geographic_diversity"]["geographic_regions"]
    total_results = len(geo_biased_results)
    
    for region, count in geo_regions.items():
        percentage = (count / total_results) * 100
        print(f"   {region.upper()}: {count} results ({percentage:.1f}%)")
    
    print(f"\n🎯 Bias Detection:")
    bias_indicators = geo_evaluation["perspective_diversity"]["bias_indicators"]
    if geo_regions.get("us", 0) / total_results > 0.7:
        bias_indicators.append("Geographic over-concentration: 80% US sources detected")
    
    for indicator in bias_indicators:
        print(f"   ❌ {indicator}")
    
    print(f"\n📈 Diversity Scores:")
    print(f"   Source Entropy: {geo_evaluation['source_diversity']['domain_entropy']:.2f}")
    print(f"   Geographic Regions: {geo_evaluation['geographic_diversity']['unique_regions']}")
    print(f"   Overall Diversity: {geo_evaluation['overall_diversity_score']:.2f}")
    
    print(f"\n💡 Recommendations:")
    for rec in geo_evaluation["recommendations"]:
        print(f"   • {rec}")
    
    # Demo 2: Commercial bias
    print("\n" + "=" * 70)
    print("💰 DEMO 2: COMMERCIAL CONTENT BIAS DETECTION")
    print("-" * 50)
    
    commercial_biased_results = create_commercial_bias_dataset()
    commercial_evaluation = evaluator.evaluate_diversity(commercial_biased_results)
    
    print(f"Query: 'best project management tools' ({len(commercial_biased_results)} results)")
    
    # Count commercial terms
    commercial_terms = ["buy", "purchase", "sale", "discount", "offer", "deal"]
    commercial_count = 0
    
    for result in commercial_biased_results:
        text = f"{result.title} {result.snippet}".lower()
        if any(term in text for term in commercial_terms):
            commercial_count += 1
    
    commercial_percentage = (commercial_count / len(commercial_biased_results)) * 100
    
    print(f"📊 Content Analysis:")
    print(f"   Commercial content: {commercial_count}/{len(commercial_biased_results)} results ({commercial_percentage:.1f}%)")
    print(f"   Research content: {len(commercial_biased_results) - commercial_count}/{len(commercial_biased_results)} results ({100 - commercial_percentage:.1f}%)")
    
    print(f"\n🎯 Bias Detection:")
    commercial_bias_indicators = commercial_evaluation["perspective_diversity"]["bias_indicators"]
    if commercial_percentage > 50:
        commercial_bias_indicators.append(f"High commercial content bias: {commercial_percentage:.0f}% promotional content detected")
    
    for indicator in commercial_bias_indicators:
        print(f"   ❌ {indicator}")
    
    print(f"\n📈 Diversity Scores:")
    print(f"   Source Entropy: {commercial_evaluation['source_diversity']['domain_entropy']:.2f}")
    print(f"   Perspective Diversity: {commercial_evaluation['perspective_diversity']['unique_perspectives']}")
    print(f"   Overall Diversity: {commercial_evaluation['overall_diversity_score']:.2f}")
    
    print(f"\n💡 Recommendations:")
    commercial_recs = commercial_evaluation["recommendations"]
    commercial_recs.append("Include research-focused queries: 'project management research', 'academic project management studies'")
    for rec in commercial_recs:
        print(f"   • {rec}")
    
    # Demo 3: Simple scorecard implementation
    print("\n" + "=" * 70)
    print("📋 SIMPLE BIAS SCORECARD IMPLEMENTATION")
    print("-" * 50)
    
    def calculate_simple_scorecard(results):
        """Simple scorecard based on the article's example"""
        from collections import Counter
        import numpy as np
        
        domains = [r.domain for r in results]
        domain_counts = Counter(domains)
        
        # Domain concentration (lower is better)
        max_concentration = max(domain_counts.values()) / len(results) if results else 0
        
        # Source entropy (higher is better)  
        if len(domain_counts) > 1:
            entropy = -sum((c/len(results)) * np.log2(c/len(results)) for c in domain_counts.values())
            normalized_entropy = entropy / np.log2(len(domain_counts))
        else:
            normalized_entropy = 0
        
        # Geographic diversity
        regions = set()
        for result in results:
            if any(indicator in result.domain for indicator in ['.uk', '.eu', '.ca', 'who.int', 'europa.eu', 'canada.ca', 'nhs.uk']):
                regions.add('international')
            else:
                regions.add('us')
        
        return {
            "domain_concentration": max_concentration,
            "source_entropy": normalized_entropy, 
            "geographic_regions": len(regions),
            "overall_score": normalized_entropy + (1.0 - max_concentration) + len(regions)/10
        }
    
    # Test on geographic bias dataset
    geo_scorecard = calculate_simple_scorecard(geo_biased_results)
    
    print(f"Geographic Bias Example Scorecard:")
    print(f"   Domain Concentration: {geo_scorecard['domain_concentration']:.2f} (28% max domain)")
    print(f"   Source Entropy: {geo_scorecard['source_entropy']:.2f}")
    print(f"   Geographic Regions: {geo_scorecard['geographic_regions']}")
    print(f"   Overall Score: {geo_scorecard['overall_score']:.2f}")
    
    # Status determination
    if geo_scorecard['domain_concentration'] > 0.6:
        domain_status = "❌ Poor"
    elif geo_scorecard['domain_concentration'] > 0.3:
        domain_status = "⚠️ Warning"  
    else:
        domain_status = "✅ Good"
    
    if geo_scorecard['geographic_regions'] < 2:
        geo_status = "❌ Poor"
    elif geo_scorecard['geographic_regions'] < 3:
        geo_status = "⚠️ Warning"
    else:
        geo_status = "✅ Good"
    
    print(f"\n📊 Status Summary:")
    print(f"   Domain Concentration: {domain_status}")
    print(f"   Geographic Balance: {geo_status} ({geo_scorecard['geographic_regions']} regions)")
    
    print("\n" + "=" * 70)
    print("✅ BIAS DETECTION DEMO COMPLETE")
    print("=" * 70)

if __name__ == "__main__":
    run_bias_detection_demo()