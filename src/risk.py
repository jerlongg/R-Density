def classify_risk(density: float, method: str = "ppm") -> dict:
    """
    Classify density into risk levels.
    Uses different thresholds depending on the density method.

    Args:
        density : density value (p/m² for ppm, score for relative)
        method  : "ppm" or "relative"

    Returns:
        dict with level, color, message
    """
    if method == "ppm":
        # Thresholds in people per m²
        if density < 2.0:
            level = "LOW"
        elif density < 4.0:
            level = "MEDIUM"
        else:
            level = "HIGH"
    else:
        # Thresholds for relative density score (per 100k px)
        if density < 1.5:
            level = "LOW"
        elif density < 4.0:
            level = "MEDIUM"
        else:
            level = "HIGH"

    colors = {"LOW": "#22c55e", "MEDIUM": "#f59e0b", "HIGH": "#ef4444"}
    messages = {
        "LOW": "Crowd is manageable.",
        "MEDIUM": "Monitor closely.",
        "HIGH": "Danger — intervene immediately.",
    }

    return {
        "level": level,
        "color": colors[level],
        "message": messages[level],
    }
