def density_ppm(count: int, frame_width: int, frame_height: int, ppm: float) -> float:
    """
    Method 1 — PPM-based density.
    Converts pixel area to real-world m² using pixels-per-meter.
    Requires user to set ppm based on their camera.

    Returns: people per m²
    """
    area_m2 = (frame_width / ppm) * (frame_height / ppm)
    if area_m2 == 0:
        return 0.0
    return round(count / area_m2, 3)


def density_relative(count: int, frame_width: int, frame_height: int) -> float:
    """
    Method 2 — Relative density.
    Normalizes people count against frame pixel area.
    No calibration needed — works on any camera.

    Returns: normalized density score (unitless)
    """
    area_px = frame_width * frame_height
    if area_px == 0:
        return 0.0
    return round((count / area_px) * 100000, 3)
