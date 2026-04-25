def classify_risk(density: float) -> dict:
    """
    Classify crowd density into risk levels.

    Args:
        density : people per square meter

    Returns:
        dict with level, color, and message
    """
    if density < 2.0:
        return {"level": "LOW", "color": "#22c55e", "message": "Crowd is manageable."}
    elif density < 4.0:
        return {"level": "MEDIUM", "color": "#f59e0b", "message": "Monitor closely."}
    else:
        return {"level": "HIGH", "color": "#ef4444", "message": "Danger — intervene immediately."}
