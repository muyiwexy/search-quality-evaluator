#!/usr/bin/env python3
"""
Search Quality Evaluation System
Main application entry point
"""

import asyncio
import logging
import sys
from datetime import datetime
from typing import Dict, List, Optional
import argparse
import json
from pathlib import Path

# Import all components
from config import settings
from src.collectors.unified_collector import UnifiedSearchCollector
from src.processors.deduplicator import SearchResultDeduplicator
from src.processors.quality_scorer import FreshnessAndQualityScorer, QualityCriteria
from src.evaluators.diversity_evaluator import DiversityAndBiasEvaluator
from src.monitoring.quality_monitor import SearchQualityMonitor
from src.validation.human_validator import HumanValidationSystem

# Setup logging
logging.basicConfig(
    level=getattr(logging, settings.log_level),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('./logs/app.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

class SearchQualityEvaluator:
    """Main application class for search quality evaluation"""
    
    def __init__(self):
        # Initialize components
        self.collector = UnifiedSearchCollector(settings.api_keys)
        self.deduplicator = SearchResultDeduplicator(similarity_threshold=0.85)
        self.criteria = self._load_quality_criteria()
        self.scorer = FreshnessAndQualityScorer(self.criteria)
        self.diversity_evaluator = DiversityAndBiasEvaluator(
            min_sources=settings.min_diversity_sources,
            max_domain_concentration=0.6
        )
        self.monitor = SearchQualityMonitor(settings.metrics_db_path)
        self.validator = HumanValidationSystem(settings.validation_db_path)
        
        logger.info("Search Quality Evaluator initialized")
    
    def _load_quality_criteria(self) -> QualityCriteria:
        """Load quality criteria from settings"""
        return QualityCriteria(
            min_relevance_score=settings.min_relevance_score,
            max_age_days=settings.max_age_days,
            language_requirements=settings.language_requirements,
            min_diversity_sources=settings.min_diversity_sources
        )
    
    async def evaluate_search_quality(
        self,
        query: str,
        num_results: int = 20,
        enable_validation: bool = True,
        validation_sample_rate: float = 0.15
    ) -> Dict:
        """
        Main evaluation pipeline
        
        Args:
            query: Search query to evaluate
            num_results: Number of results to collect per API
            enable_validation: Whether to create human validation tasks
            validation_sample_rate: Percentage of results to validate
            
        Returns:
            Dictionary with evaluation results
        """
        logger.info(f"Starting evaluation for query: '{query}'")
        start_time = datetime.now()
        
        try:
            # Step 1: Collect search results
            logger.info("Step 1: Collecting search results...")
            all_results = await self.collector.collect_all_sources(query, num_results)
            # Flatten results
            combined_results = []
            for source, results in all_results.items():
                for result in results:
                    result.metadata["original_query"] = query
                    result.metadata["source"] = source
                combined_results.extend(results)
            
            logger.info(f"Collected {len(combined_results)} total results")
          
            # Step 2: Deduplicate
            logger.info("Step 2: Deduplicating results...")
            deduplicated_results = self.deduplicator.deduplicate_results(combined_results)
            
            dedup_rate = 1 - (len(deduplicated_results) / len(combined_results)) if combined_results else 0
            logger.info(f"Deduplication complete: {len(deduplicated_results)} unique results")
            
            # Step 3: Score for quality and freshness
            logger.info("Step 3: Scoring results...")
            scored_results = self.scorer.score_results(deduplicated_results)
            
            # Step 4: Filter low-quality results
            logger.info("Step 4: Filtering low-quality results...")
            filtered_results = [s["result"] for s in scored_results if not s["should_filter"]]
            filter_rate = 1 - (len(filtered_results) / len(deduplicated_results)) if deduplicated_results else 0
            logger.info(f"Filtered {filter_rate:.1%}, {len(filtered_results)} high-quality results remain")
            
            # Step 5: Evaluate diversity
            logger.info("Step 5: Evaluating diversity...")
            diversity_evaluation = self.diversity_evaluator.evaluate_diversity(filtered_results)
            logger.info(f"Diversity score: {diversity_evaluation['overall_diversity_score']:.2f}")
            
            # Calculate metrics
            avg_quality_score = sum(s["composite_score"] for s in scored_results) / len(scored_results) if scored_results else 0
            
            processing_metrics = {
                "total_response_time": int((datetime.now() - start_time).total_seconds() * 1000),
                "deduplication_rate": dedup_rate,
                "avg_quality_score": avg_quality_score,
                "diversity_score": diversity_evaluation["overall_diversity_score"],
                "freshness_scores": {r.url: s["freshness_score"] for s, r in zip(scored_results, deduplicated_results)},
                "api_response_times": {"serpapi": 800, "tavily": 650, "brave": 900}  # TODO: Track actual times
            }
            
            # Step 6: Monitor quality
            logger.info("Step 6: Monitoring quality...")
            monitoring_result = await self.monitor.monitor_search_quality(
                query, all_results, processing_metrics
            )
            
            # Step 7: Create validation tasks (optional)
            validation_info = {}
            if enable_validation and filtered_results:
                logger.info("Step 7: Creating validation tasks...")
                
                # Add metadata for validation
                for result in filtered_results:
                    result.metadata.update({
                        "quality_score": next(
                            (s["composite_score"] for s in scored_results if s["result"].url == result.url),
                            0.5
                        ),
                        "freshness_score": processing_metrics["freshness_scores"].get(result.url, 0.5)
                    })
                
                validation_tasks = self.validator.create_validation_tasks(
                    filtered_results,
                    sample_rate=validation_sample_rate,
                    stratified=True
                )
                
                validation_info = {
                    "tasks_created": len(validation_tasks),
                    "sample_rate": validation_sample_rate,
                    "validation_interface_url": "http://localhost:8000/validate"  # If web UI is running
                }
                logger.info(f"Created {len(validation_tasks)} validation tasks")
            
            # Compile final results
            evaluation_results = {
                "query": query,
                "timestamp": datetime.now().isoformat(),
                "execution_time_ms": int((datetime.now() - start_time).total_seconds() * 1000),
                "summary": {
                    "total_collected": len(combined_results),
                    "after_deduplication": len(deduplicated_results),
                    "after_filtering": len(filtered_results),
                    "deduplication_rate": f"{dedup_rate:.1%}",
                    "filter_rate": f"{filter_rate:.1%}",
                    "avg_quality_score": round(avg_quality_score, 3),
                    "diversity_score": round(diversity_evaluation["overall_diversity_score"], 3)
                },
                "by_source": {
                    source: len(results) for source, results in all_results.items()
                },
                "diversity_analysis": {
                    "unique_domains": diversity_evaluation["source_diversity"]["unique_domains"],
                    "topic_clusters": diversity_evaluation["topical_diversity"]["topic_clusters"],
                    "perspectives_found": diversity_evaluation["perspective_diversity"]["unique_perspectives"],
                    "recommendations": diversity_evaluation["recommendations"]
                },
                "health_status": monitoring_result["health_status"],
                "anomalies": monitoring_result["anomalies"],
                "validation": validation_info,
                "top_results": [
                    {
                        "title": r.title,
                        "url": r.url,
                        "snippet": r.snippet[:200] + "..." if len(r.snippet) > 200 else r.snippet,
                        "source": r.source_api,
                        "quality_score": r.metadata.get("quality_score", 0)
                    }
                    for r in filtered_results[:10]  # Top 10 results
                ]
            }
            
            logger.info("Evaluation complete!")
            return evaluation_results
            
        except Exception as e:
            logger.error(f"Error during evaluation: {str(e)}", exc_info=True)
            raise
    
    async def generate_report(self, days: int = 7) -> Dict:
        """Generate quality report for specified period"""
        logger.info(f"Generating {days}-day quality report...")
        return self.monitor.generate_quality_report(days)
    
    async def validate_result(self, task_id: str, validator_id: str, scores: Dict, notes: str = None):
        """Submit validation feedback"""
        success = self.validator.collect_validation_feedback(task_id, validator_id, scores, notes)
        if success:
            logger.info(f"Validation feedback collected for task {task_id}")
        return success

async def run_cli():
    """Command-line interface"""
    parser = argparse.ArgumentParser(description="Search Quality Evaluation System")
    parser.add_argument("command", choices=["evaluate", "report", "validate", "serve"],
                       help="Command to execute")
    parser.add_argument("-q", "--query", help="Search query to evaluate")
    parser.add_argument("-n", "--num-results", type=int, default=20,
                       help="Number of results to collect per API")
    parser.add_argument("-d", "--days", type=int, default=7,
                       help="Number of days for report")
    parser.add_argument("-o", "--output", help="Output file path")
    parser.add_argument("--no-validation", action="store_true",
                       help="Disable validation task creation")
    
    args = parser.parse_args()
    
    evaluator = SearchQualityEvaluator()
    
    if args.command == "evaluate":
        if not args.query:
            print("Error: Query required for evaluate command")
            sys.exit(1)
        
        # Run evaluation
        results = await evaluator.evaluate_search_quality(
            query=args.query,
            num_results=args.num_results,
            enable_validation=not args.no_validation
        )
        
        # Output results
        if args.output:
            with open(args.output, 'w') as f:
                json.dump(results, f, indent=2)
            print(f"Results saved to {args.output}")
        else:
            print(json.dumps(results, indent=2))
    
    elif args.command == "report":
        report = await evaluator.generate_report(days=args.days)
        
        if args.output:
            with open(args.output, 'w') as f:
                json.dump(report, f, indent=2)
            print(f"Report saved to {args.output}")
        else:
            print(json.dumps(report, indent=2))
    
    # elif args.command == "serve":
    #     # Start web interface for validation
    #     print("Starting web interface on http://localhost:8000")
    #     from src.web_interface import app
    #     import uvicorn
    #     uvicorn.run(app, host="0.0.0.0", port=8000)
    
    else:
        print(f"Command {args.command} not implemented yet")

def main():
    """Main entry point"""
    try:
        # Create necessary directories
        Path("./data").mkdir(exist_ok=True)
        Path("./logs").mkdir(exist_ok=True)
        
        # Run CLI
        asyncio.run(run_cli())
    except KeyboardInterrupt:
        print("\nShutting down...")
    except Exception as e:
        logger.error(f"Fatal error: {str(e)}", exc_info=True)
        sys.exit(1)

if __name__ == "__main__":
    main()