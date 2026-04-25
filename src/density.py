def calculate_density(count: int, frame_width: int, frame_height: int, ppm: float = 100.0) -> float:
    """
    Calculate crowd density (people per square meter).

    Args:
        count      : number of detected people
        frame_width  : frame width in pixels
        frame_height : frame height in pixels
        ppm        : pixels per meter (default 100 — tune per camera)

    Returns:
        density as float (people/m²)
    """
    area_m2 = (frame_width / ppm) * (frame_height / ppm)
    if area_m2 == 0:
        return 0.0
    return round(count / area_m2, 3)
