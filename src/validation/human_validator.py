import random
import sqlite3
from typing import Any, List, Dict, Optional, Callable
from dataclasses import dataclass
import json
from datetime import datetime
import hashlib

import numpy as np
import pandas as pd

from src.collectors.unified_collector import SearchResult

@dataclass
class ValidationTask:
    """Task for human validation"""
    task_id: str
    query: str
    result: SearchResult
    evaluation_criteria: Dict[str, str]
    created_at: datetime = None
    completed_at: Optional[datetime] = None
    validator_id: Optional[str] = None
    validation_scores: Optional[Dict[str, float]] = None
    validation_notes: Optional[str] = None
    
    def __post_init__(self):
        if self.created_at is None:
            self.created_at = datetime.now()
        if self.task_id is None:
            # Generate unique task ID
            content = f"{self.query}{self.result.url}{self.created_at}"
            self.task_id = hashlib.md5(content.encode()).hexdigest()[:12]

class HumanValidationSystem:
    def __init__(self, db_path: str = "validation_feedback.db"):
        self.db_path = db_path
        self._init_database()
        self.validation_queue = []
        self.ml_model = None  # Placeholder for ML model trained on feedback
        
    def _init_database(self):
        """Initialize database for storing validation feedback"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS validation_tasks (
                task_id TEXT PRIMARY KEY,
                query TEXT,
                result_url TEXT,
                result_title TEXT,
                result_snippet TEXT,
                created_at DATETIME,
                completed_at DATETIME,
                validator_id TEXT,
                validation_scores TEXT,
                validation_notes TEXT,
                auto_scores TEXT
            )
        """)
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS feedback_training_data (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                feature_vector TEXT,
                human_scores TEXT,
                auto_scores TEXT,
                agreement_rate REAL
            )
        """)
        
        conn.commit()
        conn.close()
    
    def create_validation_tasks(
        self,
        search_results: List[SearchResult],
        sample_rate: float = 0.1,
        stratified: bool = True
    ) -> List[ValidationTask]:
        """Create validation tasks by sampling from search results"""
        tasks = []
        
        if stratified:
            # Stratified sampling by source and quality score
            results_by_category = self._stratify_results(search_results)
            
            for category, results in results_by_category.items():
                # Sample from each category
                n_samples = max(1, int(len(results) * sample_rate))
                sampled = random.sample(results, n_samples)
                
                for result in sampled:
                    task = ValidationTask(
                        task_id=None,
                        query=result.metadata.get("original_query", ""),
                        result=result,
                        evaluation_criteria=self._get_evaluation_criteria(category)
                    )
                    tasks.append(task)
        else:
            # Simple random sampling
            n_samples = max(1, int(len(search_results) * sample_rate))
            sampled = random.sample(search_results, n_samples)
            
            for result in sampled:
                task = ValidationTask(
                    task_id=None,
                    query=result.metadata.get("original_query", ""),
                    result=result,
                    evaluation_criteria=self._get_default_criteria()
                )
                tasks.append(task)
        
        # Store tasks in database
        self._store_validation_tasks(tasks)
        
        return tasks
    
    def _stratify_results(self, results: List[SearchResult]) -> Dict[str, List[SearchResult]]:
        """Stratify results for balanced sampling"""
        categories = {
            "high_quality_recent": [],
            "high_quality_older": [],
            "medium_quality": [],
            "low_quality": [],
            "diverse_sources": [],
            "dominant_sources": []
        }
        
        for result in results:
            # Categorize based on metadata
            quality_score = result.metadata.get("quality_score", 0.5)
            freshness_score = result.metadata.get("freshness_score", 0.5)
            source_rank = result.metadata.get("source_diversity_rank", "medium")
            
            if quality_score > 0.8:
                if freshness_score > 0.8:
                    categories["high_quality_recent"].append(result)
                else:
                    categories["high_quality_older"].append(result)
            elif quality_score > 0.5:
                categories["medium_quality"].append(result)
            else:
                categories["low_quality"].append(result)
            
            if source_rank == "diverse":
                categories["diverse_sources"].append(result)
            elif source_rank == "dominant":
                categories["dominant_sources"].append(result)
        
        # Remove empty categories
        return {k: v for k, v in categories.items() if v}
    
    def collect_validation_feedback(
        self,
        task_id: str,
        validator_id: str,
        scores: Dict[str, float],
        notes: Optional[str] = None
    ) -> bool:
        """Collect feedback from human validators"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            cursor.execute("""
                UPDATE validation_tasks
                SET completed_at = ?, validator_id = ?, 
                    validation_scores = ?, validation_notes = ?
                WHERE task_id = ?
            """, (
                datetime.now(),
                validator_id,
                json.dumps(scores),
                notes,
                task_id
            ))
            
            conn.commit()
            
            # Trigger model update if enough feedback collected
            if self._should_update_model():
                self._schedule_model_update()
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error collecting feedback: {e}")
            return False
        finally:
            conn.close()
    
    def generate_validation_interface(self, task: ValidationTask) -> Dict[str, Any]:
        """Generate validation interface data for human reviewers"""
        return {
            "task_id": task.task_id,
            "instructions": "Please evaluate this search result for the given query",
            "query": task.query,
            "result": {
                "title": task.result.title,
                "url": task.result.url,
                "snippet": task.result.snippet,
                "published_date": task.result.published_date.isoformat() if task.result.published_date else None,
                "source": task.result.source_api
            },
            "evaluation_form": {
                "relevance": {
                    "question": "How relevant is this result to the query?",
                    "type": "scale",
                    "min": 1,
                    "max": 5,
                    "labels": {1: "Not relevant", 3: "Somewhat relevant", 5: "Highly relevant"}
                },
                "quality": {
                    "question": "Rate the quality of this content",
                    "type": "scale",
                    "min": 1,
                    "max": 5,
                    "labels": {1: "Poor", 3: "Average", 5: "Excellent"}
                },
                "trustworthiness": {
                    "question": "How trustworthy is this source?",
                    "type": "scale",
                    "min": 1,
                    "max": 5,
                    "labels": {1: "Not trustworthy", 3: "Moderately trustworthy", 5: "Highly trustworthy"}
                },
                "completeness": {
                    "question": "Does this result provide complete information?",
                    "type": "binary",
                    "options": ["Yes", "No"]
                },
                "bias_detected": {
                    "question": "Do you detect any bias in this content?",
                    "type": "multiple_choice",
                    "options": ["No bias", "Slight bias", "Moderate bias", "Strong bias"]
                },
                "would_use": {
                    "question": "Would you use this result for answering the query?",
                    "type": "binary",
                    "options": ["Yes", "No"]
                }
            },
            "additional_feedback": {
                "type": "text",
                "placeholder": "Any additional comments or observations?"
            }
        }
    
    def calculate_inter_rater_agreement(self, time_window_hours: int = 168) -> Dict[str, float]:
        """Calculate agreement between multiple validators"""
        conn = sqlite3.connect(self.db_path)
        
        # Get tasks validated by multiple people
        query = """
            SELECT query, result_url, validation_scores, validator_id
            FROM validation_tasks
            WHERE completed_at > datetime('now', '-{} hours')
            AND validation_scores IS NOT NULL
        """.format(time_window_hours)
        
        df = pd.read_sql_query(query, conn)
        conn.close()
        
        if df.empty:
            return {"agreement_rate": 0.0, "metrics": {}}
        
        # Group by task (query + URL)
        task_groups = df.groupby(['query', 'result_url'])
        
        agreements = []
        for task_key, group in task_groups:
            if len(group) < 2:
                continue
            
            # Parse scores
            scores_by_validator = {}
            for _, row in group.iterrows():
                scores = json.loads(row['validation_scores'])
                scores_by_validator[row['validator_id']] = scores
            
            # Calculate agreement for each metric
            for metric in ['relevance', 'quality', 'trustworthiness']:
                metric_scores = [
                    scores.get(metric, 0) 
                    for scores in scores_by_validator.values()
                ]
                
                if len(metric_scores) >= 2:
                    # Simple agreement: scores within 1 point of each other
                    agreement = all(
                        abs(s1 - s2) <= 1 
                        for s1 in metric_scores 
                        for s2 in metric_scores
                    )
                    agreements.append(agreement)
        
        agreement_rate = sum(agreements) / len(agreements) if agreements else 0.0
        
        return {
            "agreement_rate": agreement_rate,
            "n_multi_validated": len(agreements),
            "recommendation": "Good agreement" if agreement_rate > 0.7 else "Review validation criteria"
        }
    
    def train_quality_model_from_feedback(self) -> Optional[object]:
        """Train ML model from human feedback to improve automatic scoring"""
        conn = sqlite3.connect(self.db_path)
        
        # Load completed validation tasks
        query = """
            SELECT * FROM validation_tasks
            WHERE validation_scores IS NOT NULL
            AND auto_scores IS NOT NULL
        """
        
        df = pd.read_sql_query(query, conn)
        
        if len(df) < 100:  # Need sufficient training data
            return None
        
        # Prepare training data
        X = []  # Features from auto scores
        y = []  # Human validation scores
        
        for _, row in df.iterrows():
            auto_scores = json.loads(row['auto_scores'])
            human_scores = json.loads(row['validation_scores'])
            
            # Extract features
            features = [
                auto_scores.get('freshness_score', 0),
                auto_scores.get('quality_score', 0),
                auto_scores.get('diversity_score', 0),
                auto_scores.get('source_authority', 0),
                auto_scores.get('content_length', 0) / 1000,  # Normalize
                auto_scores.get('has_date', 0),
                auto_scores.get('has_author', 0)
            ]
            
            # Target: human relevance score
            target = human_scores.get('relevance', 3) / 5.0  # Normalize to 0-1
            
            X.append(features)
            y.append(target)
        
        # Train model
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.model_selection import train_test_split
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        
        # Evaluate
        train_score = model.score(X_train, y_train)
        test_score = model.score(X_test, y_test)
        
        # Store training metadata
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO feedback_training_data
            (feature_vector, human_scores, auto_scores, agreement_rate)
            VALUES (?, ?, ?, ?)
        """, (
            json.dumps(["freshness", "quality", "diversity", "authority", "length", "has_date", "has_author"]),
            json.dumps({"train_score": train_score, "test_score": test_score}),
            json.dumps({"model": "RandomForestRegressor", "n_samples": len(df)}),
            test_score
        ))
        
        conn.commit()
        conn.close()
        
        self.ml_model = model
        return model
    
    def apply_learned_scoring(self, result: SearchResult, auto_scores: Dict[str, float]) -> float:
        """Apply ML model to predict human-like quality score"""
        if self.ml_model is None:
            return auto_scores.get('quality_score', 0.5)
        
        # Prepare features
        features = [
            auto_scores.get('freshness_score', 0),
            auto_scores.get('quality_score', 0),
            auto_scores.get('diversity_score', 0),
            auto_scores.get('source_authority', 0),
            len(result.content or result.snippet) / 1000,
            1.0 if result.published_date else 0.0,
            1.0 if result.author else 0.0
        ]
        
        # Predict human-like score
        predicted_score = self.ml_model.predict([features])[0]
        
        # Blend with auto score (gradually increase ML influence)
        ml_weight = min(0.7, self._get_model_confidence())
        blended_score = (
            ml_weight * predicted_score + 
            (1 - ml_weight) * auto_scores.get('quality_score', 0.5)
        )
        
        return blended_score
    
    def generate_feedback_report(self) -> Dict[str, Any]:
        """Generate report on validation feedback and model performance"""
        conn = sqlite3.connect(self.db_path)
        
        # Load validation data
        validations_df = pd.read_sql_query(
            """
            SELECT * FROM validation_tasks
            WHERE completed_at IS NOT NULL
            """,
            conn
        )
        
        training_df = pd.read_sql_query(
            "SELECT * FROM feedback_training_data ORDER BY timestamp DESC LIMIT 10",
            conn
        )
        
        conn.close()
        
        report = {
            "validation_summary": {
                "total_validated": len(validations_df),
                "validators": validations_df['validator_id'].nunique() if not validations_df.empty else 0,
                "avg_completion_time": self._calculate_avg_completion_time(validations_df)
            },
            "quality_insights": self._analyze_quality_patterns(validations_df),
            "model_performance": self._get_model_performance(training_df),
            "recommendations": self._generate_feedback_recommendations(validations_df)
        }
        
        return report
    
    def _calculate_avg_completion_time(self, df: pd.DataFrame) -> float:
        """Calculate average time to complete validation tasks"""
        if df.empty:
            return 0.0
        
        df['created_at'] = pd.to_datetime(df['created_at'])
        df['completed_at'] = pd.to_datetime(df['completed_at'])
        
        completion_times = (df['completed_at'] - df['created_at']).dt.total_seconds() / 3600
        return completion_times.mean()
    
    def _analyze_quality_patterns(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze patterns in human quality assessments"""
        if df.empty:
            return {}
        
        patterns = {
            "common_quality_issues": [],
            "highly_rated_sources": [],
            "problematic_queries": []
        }
        
        # Analyze validation scores
        for _, row in df.iterrows():
            if row['validation_scores']:
                scores = json.loads(row['validation_scores'])
                
                # Track low-quality patterns
                if scores.get('quality', 5) <= 2:
                    patterns["common_quality_issues"].append({
                        "url": row['result_url'],
                        "issue": row['validation_notes']
                    })
        
        return patterns
    
    def _get_model_performance(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Get model performance metrics"""
        if df.empty or self.ml_model is None:
            return {"status": "No model trained yet"}
        
        latest = df.iloc[0]
        scores = json.loads(latest['human_scores'])
        
        return {
            "model_type": "RandomForestRegressor",
            "train_score": scores.get('train_score', 0),
            "test_score": scores.get('test_score', 0),
            "last_updated": latest['timestamp'],
            "confidence_level": self._get_model_confidence()
        }
    
    def _get_model_confidence(self) -> float:
        """Calculate confidence in ML model based on training data"""
        conn = sqlite3.connect(self.db_path)
        
        # Count training samples
        count = conn.execute(
            "SELECT COUNT(*) FROM validation_tasks WHERE validation_scores IS NOT NULL"
        ).fetchone()[0]
        
        conn.close()
        
        # Confidence increases with more training data
        return min(1.0, count / 1000)  # Full confidence at 1000+ samples
    
    def _should_update_model(self) -> bool:
        """Check if model should be updated"""
        conn = sqlite3.connect(self.db_path)
        
        # Count new validations since last training
        new_validations = conn.execute("""
            SELECT COUNT(*) FROM validation_tasks
            WHERE completed_at > (
                SELECT MAX(timestamp) FROM feedback_training_data
            )
        """).fetchone()[0]
        
        conn.close()
        
        # Update if we have 50+ new validations
        return new_validations >= 50
    
    def _generate_feedback_recommendations(self, df: pd.DataFrame) -> List[str]:
        """Generate recommendations based on feedback analysis"""
        recommendations = []
        
        if df.empty:
            recommendations.append("Increase validation sample rate to gather more feedback")
            return recommendations
        
        # Analyze agreement rates
        agreement = self.calculate_inter_rater_agreement()
        if agreement['agreement_rate'] < 0.7:
            recommendations.append(
                "Low inter-rater agreement detected. Consider clarifying validation criteria."
            )
        
        # Check for systematic biases
        if 'validation_scores' in df.columns:
            avg_scores = []
            for scores_json in df['validation_scores'].dropna():
                scores = json.loads(scores_json)
                avg_scores.append(scores.get('relevance', 3))
            
            if avg_scores:
                avg_relevance = np.mean(avg_scores)
                if avg_relevance < 3:
                    recommendations.append(
                        "Average relevance scores are low. Review search query formulation."
                    )
        
        # Model performance
        if hasattr(self, 'ml_model') and self.ml_model:
            if self._get_model_confidence() < 0.5:
                recommendations.append(
                    f"Model confidence is low ({self._get_model_confidence():.1%}). "
                    "Continue collecting validation feedback."
                )
        
        return recommendations
    
    def _get_evaluation_criteria(self, category: str) -> Dict[str, str]:
        """Get evaluation criteria based on result category"""
        base_criteria = self._get_default_criteria()
        
        # Add category-specific criteria
        if "high_quality" in category:
            base_criteria["authority_check"] = "Verify source credentials and expertise"
        
        if "recent" in category:
            base_criteria["freshness_check"] = "Confirm information is current and up-to-date"
        
        if "diverse" in category:
            base_criteria["perspective_check"] = "Assess if viewpoint adds unique value"
        
        return base_criteria
    
    def _get_default_criteria(self) -> Dict[str, str]:
        """Get default evaluation criteria"""
        return {
            "relevance": "How well does this result answer the query?",
            "accuracy": "Is the information factually correct?",
            "completeness": "Does it provide comprehensive information?",
            "clarity": "Is the content clear and well-structured?",
            "bias": "Is there noticeable bias or one-sided presentation?"
        }
    
    def _store_validation_tasks(self, tasks: List[ValidationTask]):
        """Store validation tasks in database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        for task in tasks:
            cursor.execute("""
                INSERT OR REPLACE INTO validation_tasks
                (task_id, query, result_url, result_title, result_snippet, 
                 created_at, auto_scores)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                task.task_id,
                task.query,
                task.result.url,
                task.result.title,
                task.result.snippet,
                task.created_at,
                json.dumps(task.result.metadata)  # Store auto scores
            ))
        
        conn.commit()
        conn.close()
    
    def _schedule_model_update(self):
        """Schedule model update task"""
        # In production, this would trigger an async job
        # For now, we'll just log the intent
        self.logger.info("Model update scheduled based on new validation feedback")
        
        # Could integrate with job schedulers like Celery, Airflow, etc.
        # Example: celery_app.send_task('update_quality_model')
