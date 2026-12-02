# Smart Exam Monitoring & Integrity Analytics Platform
# Team 4: Data Science Module
# Package initializer for src modules (lazy exports to avoid eager SciPy import cost)

__all__ = [
    "calculate_score_distribution_statistics",
    "analyze_weight_sensitivity",
    "analyze_threshold_sensitivity",
    "generate_synthetic_scenarios",
    "compare_scenarios",
    "analyze_bias_and_misleading_proxies",
    "get_calibration_recommendations",
    "evaluate_validation_metrics",
]


def __getattr__(name: str):
    if name in __all__:
        from src import sprint5_analytics
        return getattr(sprint5_analytics, name)
    raise AttributeError(f"module 'src' has no attribute {name!r}")
