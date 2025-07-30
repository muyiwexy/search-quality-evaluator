from collections import Counter
from datetime import datetime
import sqlite3
from typing import Any, Dict, List
from venv import logger
import numpy as np
import pandas as pd
import logging

from src.collectors.unified_collector import SearchResult

class SearchQualityMonitor:
    def __init__(self, db_path: str = "search_quality_metrics.db"):
        self.db_path = db_path
        self.logger = logging.getLogger(__name__)
        self._init_database()
        self.alert_thresholds = self._load_alert_thresholds()
        
    def _init_database(self):
        """Initialize SQLite database for metrics storage"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Create tables for metrics storage
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS search_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                query TEXT,
                api_source TEXT,
                total_results INTEGER,
                unique_domains INTEGER,
                avg_freshness_score REAL,
                avg_quality_score REAL,
                diversity_score REAL,
                deduplication_rate REAL,
                response_time_ms INTEGER,
                error_type TEXT
            )
        """)
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS quality_trends (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                metric_name TEXT,
                metric_value REAL,
                rolling_avg_7d REAL,
                rolling_avg_30d REAL,
                anomaly_detected BOOLEAN
            )
        """)
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS api_performance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                api_name TEXT,
                success_rate REAL,
                avg_response_time_ms INTEGER,
                error_count INTEGER,
                quota_usage_percent REAL
            )
        """)
        
        conn.commit()
        conn.close()
    
    async def monitor_search_quality(
        self,
        query: str,
        results: Dict[str, List[SearchResult]],
        processing_metrics: Dict[str, Any]
    ):
        """Monitor and record search quality metrics"""
        metrics = await self._calculate_metrics(query, results, processing_metrics)
        
        # Store metrics
        self._store_metrics(metrics)
        
        # Check for anomalies
        anomalies = self._detect_anomalies(metrics)
        
        # Send alerts if needed
        if anomalies:
            await self._send_alerts(anomalies)
        
        # Update trends
        self._update_trends(metrics)
        
        return {
            "metrics": metrics,
            "anomalies": anomalies,
            "health_status": self._calculate_health_status(metrics)
        }
    
    async def _calculate_metrics(
        self,
        query: str,
        results: Dict[str, List[SearchResult]],
        processing_metrics: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Calculate comprehensive quality metrics"""
        all_results = []
        for source_results in results.values():
            all_results.extend(source_results)
        
        if not all_results:
            return {
                "query": query,
                "timestamp": datetime.now(),
                "total_results": 0,
                "metrics": {}
            }
        
        # Calculate various metrics
        metrics = {
            "query": query,
            "timestamp": datetime.now(),
            "total_results": len(all_results),
            "by_source": {}
        }
        
        # Per-source metrics
        for source, source_results in results.items():
            if source_results:
                metrics["by_source"][source] = {
                    "count": len(source_results),
                    "unique_domains": len(set(r.domain for r in source_results)),
                    "avg_freshness": np.mean([
                        processing_metrics.get("freshness_scores", {}).get(r.url, 0.5)
                        for r in source_results
                    ]),
                    "has_content": sum(1 for r in source_results if r.content) / len(source_results),
                    "response_time_ms": processing_metrics.get("api_response_times", {}).get(source, 0)
                }
        
        # Aggregate metrics
        metrics["aggregate"] = {
            "unique_domains": len(set(r.domain for r in all_results)),
            "domain_concentration": self._calculate_domain_concentration(all_results),
            "deduplication_rate": processing_metrics.get("deduplication_rate", 0),
            "avg_quality_score": processing_metrics.get("avg_quality_score", 0),
            "diversity_score": processing_metrics.get("diversity_score", 0),
            "coverage_score": self._calculate_coverage_score(all_results)
        }
        
        # Performance metrics
        metrics["performance"] = {
            "total_response_time_ms": processing_metrics.get("total_response_time", 0),
            "processing_time_ms": processing_metrics.get("processing_time", 0),
            "memory_usage_mb": processing_metrics.get("memory_usage_mb", 0)
        }
        
        return metrics
    
    def _calculate_domain_concentration(self, results: List[SearchResult]) -> float:
        """Calculate Herfindahl-Hirschman Index for domain concentration"""
        if not results:
            return 0.0
        
        domain_counts = Counter(r.domain for r in results)
        total = len(results)
        
        hhi = sum((count / total) ** 2 for count in domain_counts.values())
        return hhi
    
    def _calculate_coverage_score(self, results: List[SearchResult]) -> float:
        """Calculate how well results cover different aspects of a topic"""
        if len(results) < 3:
            return 0.0
        
        # Simple coverage based on title diversity
        unique_title_words = set()
        for result in results:
            # Extract meaningful words from titles
            words = set(result.title.lower().split())
            # Remove common words
            words = words - {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for'}
            unique_title_words.update(words)
        
        # More unique words = better coverage
        coverage = min(1.0, len(unique_title_words) / (len(results) * 3))
        return coverage
    
    def _detect_anomalies(self, metrics: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Detect anomalies in quality metrics"""
        anomalies = []
        
        # Check against historical baselines
        conn = sqlite3.connect(self.db_path)
        
        # Load recent metrics for comparison
        recent_metrics = pd.read_sql_query(
            """
            SELECT * FROM search_metrics 
            WHERE timestamp > datetime('now', '-7 days')
            ORDER BY timestamp DESC
            """,
            conn
        )
        
        if not recent_metrics.empty:
            # Check for sudden drops in quality
            current_quality = metrics["aggregate"]["avg_quality_score"]
            historical_quality = recent_metrics["avg_quality_score"].mean()
            
            if current_quality < historical_quality * 0.7:  # 30% drop
                anomalies.append({
                    "type": "quality_drop",
                    "severity": "high",
                    "message": f"Quality score dropped to {current_quality:.2f} from average {historical_quality:.2f}",
                    "metric": "avg_quality_score",
                    "current_value": current_quality,
                    "expected_value": historical_quality
                })
            
            # Check for diversity issues
            current_diversity = metrics["aggregate"]["diversity_score"]
            if current_diversity < self.alert_thresholds["min_diversity_score"]:
                anomalies.append({
                    "type": "low_diversity",
                    "severity": "medium",
                    "message": f"Diversity score {current_diversity:.2f} below threshold",
                    "metric": "diversity_score",
                    "current_value": current_diversity,
                    "threshold": self.alert_thresholds["min_diversity_score"]
                })
            
            # Check for API failures
            for source, source_metrics in metrics["by_source"].items():
                if source_metrics["count"] == 0:
                    anomalies.append({
                        "type": "api_failure",
                        "severity": "high",
                        "message": f"No results from {source} API",
                        "api": source
                    })
                
                # Check response times
                response_time = source_metrics.get("response_time_ms", 0)
                if response_time > self.alert_thresholds["max_response_time_ms"]:
                    anomalies.append({
                        "type": "slow_response",
                        "severity": "medium",
                        "message": f"{source} API response time {response_time}ms exceeds threshold",
                        "api": source,
                        "response_time": response_time
                    })
        
        conn.close()
        return anomalies
    
    def _store_metrics(self, metrics: Dict[str, Any]):
        if "aggregate" not in metrics:
            logger.warning("No aggregate metrics available to store. Skipping.")
            return
        """Store metrics in database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Store aggregate metrics
        cursor.execute("""
            INSERT INTO search_metrics (
                query, api_source, total_results, unique_domains,
                avg_freshness_score, avg_quality_score, diversity_score,
                deduplication_rate, response_time_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            metrics["query"],
            "aggregate",
            metrics["total_results"],
            metrics["aggregate"]["unique_domains"],
            metrics["aggregate"].get("avg_freshness", 0),
            metrics["aggregate"]["avg_quality_score"],
            metrics["aggregate"]["diversity_score"],
            metrics["aggregate"]["deduplication_rate"],
            metrics["performance"]["total_response_time_ms"]
        ))
        
        # Store per-source metrics
        for source, source_metrics in metrics["by_source"].items():
            cursor.execute("""
                INSERT INTO search_metrics (
                    query, api_source, total_results, unique_domains,
                    avg_freshness_score, response_time_ms
                ) VALUES (?, ?, ?, ?, ?, ?)
            """, (
                metrics["query"],
                source,
                source_metrics["count"],
                source_metrics["unique_domains"],
                source_metrics["avg_freshness"],
                source_metrics["response_time_ms"]
            ))
        
        conn.commit()
        conn.close()
    
    def _update_trends(self, metrics: Dict[str, Any]):
        """Update trend calculations"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Calculate rolling averages
        for metric_name in ["avg_quality_score", "diversity_score", "deduplication_rate"]:
            current_value = metrics["aggregate"].get(metric_name, 0)
            
            # Get historical data
            historical_7d = pd.read_sql_query(
                f"""
                SELECT {metric_name} FROM search_metrics
                WHERE timestamp > datetime('now', '-7 days')
                AND api_source = 'aggregate'
                """,
                conn
            )
            
            historical_30d = pd.read_sql_query(
                f"""
                SELECT {metric_name} FROM search_metrics
                WHERE timestamp > datetime('now', '-30 days')
                AND api_source = 'aggregate'
                """,
                conn
            )
            
            avg_7d = historical_7d[metric_name].mean() if not historical_7d.empty else current_value
            avg_30d = historical_30d[metric_name].mean() if not historical_30d.empty else current_value
            
            # Detect if current value is anomalous
            anomaly = abs(current_value - avg_7d) > 2 * historical_7d[metric_name].std() if not historical_7d.empty else False
            
            cursor.execute("""
                INSERT INTO quality_trends (
                    metric_name, metric_value, rolling_avg_7d, rolling_avg_30d, anomaly_detected
                ) VALUES (?, ?, ?, ?, ?)
            """, (metric_name, current_value, avg_7d, avg_30d, anomaly))
        
        conn.commit()
        conn.close()
    
    async def _send_alerts(self, anomalies: List[Dict[str, Any]]):
        """Send alerts for detected anomalies"""
        if not anomalies:
            return
        
        # Log all anomalies
        for anomaly in anomalies:
            self.logger.warning(f"Anomaly detected: {anomaly}")
        
        # Send high-severity alerts
        high_severity = [a for a in anomalies if a.get("severity") == "high"]
        
        if high_severity:
            alert_message = self._format_alert_message(high_severity)
            
            # Send to configured channels (email, Slack, etc.)
            # Example: Email alert
            if hasattr(self, 'alert_email'):
                await self._send_email_alert(alert_message)
            
            # Example: Webhook alert
            if hasattr(self, 'alert_webhook'):
                await self._send_webhook_alert(alert_message)
    
    def _calculate_health_status(self, metrics: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate overall system health status"""
        health_score = 100.0
        issues = []
        
        # Check quality metrics
        quality_score = metrics["aggregate"]["avg_quality_score"]
        if quality_score < 0.5:
            health_score -= 30
            issues.append("Low average quality score")
        elif quality_score < 0.7:
            health_score -= 15
            issues.append("Below target quality score")
        
        # Check diversity
        diversity_score = metrics["aggregate"]["diversity_score"]
        if diversity_score < 0.4:
            health_score -= 20
            issues.append("Poor result diversity")
        
        # Check API performance
        for source, source_metrics in metrics["by_source"].items():
            if source_metrics["count"] == 0:
                health_score -= 20
                issues.append(f"{source} API not returning results")
            
            response_time = source_metrics.get("response_time_ms", 0)
            if response_time > 5000:
                health_score -= 10
                issues.append(f"{source} API slow response")
        
        # Determine status
        if health_score >= 90:
            status = "healthy"
        elif health_score >= 70:
            status = "degraded"
        elif health_score >= 50:
            status = "unhealthy"
        else:
            status = "critical"
        
        return {
            "status": status,
            "health_score": max(0, health_score),
            "issues": issues,
            "last_check": datetime.now().isoformat()
        }
    
    def generate_quality_report(self, days: int = 7) -> Dict[str, Any]:
        """Generate quality report for specified period"""
        conn = sqlite3.connect(self.db_path)
        
        # Load metrics
        metrics_df = pd.read_sql_query(
            f"""
            SELECT * FROM search_metrics
            WHERE timestamp > datetime('now', '-{days} days')
            AND api_source = 'aggregate'
            """,
            conn
        )
        
        trends_df = pd.read_sql_query(
            f"""
            SELECT * FROM quality_trends
            WHERE timestamp > datetime('now', '-{days} days')
            """,
            conn
        )
        
        api_perf_df = pd.read_sql_query(
            f"""
            SELECT * FROM api_performance
            WHERE timestamp > datetime('now', '-{days} days')
            """,
            conn
        )
        
        conn.close()
        
        report = {
            "period": f"Last {days} days",
            "generated_at": datetime.now().isoformat(),
            "summary": {
                "total_searches": len(metrics_df),
                "avg_quality_score": metrics_df["avg_quality_score"].mean(),
                "avg_diversity_score": metrics_df["diversity_score"].mean(),
                "avg_response_time_ms": metrics_df["response_time_ms"].mean()
            },
            "quality_trends": {},
            "api_performance": {},
            "recommendations": []
        }
        
        # Analyze trends
        for metric in ["avg_quality_score", "diversity_score"]:
            if metric in trends_df.columns:
                trend_data = trends_df[trends_df["metric_name"] == metric]
                if not trend_data.empty:
                    report["quality_trends"][metric] = {
                        "current": trend_data.iloc[-1]["metric_value"],
                        "avg_7d": trend_data.iloc[-1]["rolling_avg_7d"],
                        "avg_30d": trend_data.iloc[-1]["rolling_avg_30d"],
                        "trend": "improving" if trend_data.iloc[-1]["metric_value"] > trend_data.iloc[-1]["rolling_avg_7d"] else "declining"
                    }
        
        # API performance summary
        if not api_perf_df.empty:
            for api in api_perf_df["api_name"].unique():
                api_data = api_perf_df[api_perf_df["api_name"] == api]
                report["api_performance"][api] = {
                    "success_rate": api_data["success_rate"].mean(),
                    "avg_response_time_ms": api_data["avg_response_time_ms"].mean(),
                    "total_errors": api_data["error_count"].sum()
                }
        
        # Generate recommendations
        if report["summary"]["avg_quality_score"] < 0.7:
            report["recommendations"].append(
                "Consider reviewing and updating quality criteria - average score below target"
            )
        
        if report["summary"]["avg_diversity_score"] < 0.5:
            report["recommendations"].append(
                "Increase source diversity by adding more search APIs or adjusting queries"
            )
        
        for api, perf in report["api_performance"].items():
            if perf["success_rate"] < 0.9:
                report["recommendations"].append(
                    f"Investigate {api} API reliability issues - success rate {perf['success_rate']:.1%}"
                )
        
        return report
    
    def _load_alert_thresholds(self) -> Dict[str, float]:
        """Load configurable alert thresholds"""
        return {
            "min_quality_score": 0.5,
            "min_diversity_score": 0.4,
            "max_response_time_ms": 5000,
            "min_success_rate": 0.9,
            "max_error_rate": 0.1
        }
    
    def _format_alert_message(self, anomalies: List[Dict[str, Any]]) -> str:
        """Format alert message for notifications"""
        message = "Search Quality Alert\n"
        message += "=" * 40 + "\n\n"
        
        for anomaly in anomalies:
            message += f"Type: {anomaly['type']}\n"
            message += f"Severity: {anomaly['severity']}\n"
            message += f"Message: {anomaly['message']}\n"
            message += "-" * 20 + "\n"
        
        return message
