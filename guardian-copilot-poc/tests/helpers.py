from guardian.world_model.world import WorldModel


def make_world(ttc_target=5.0, speed=13.9, driver="ALERT", road="dry",
               abs_health="healthy", conf=0.95, camera_ok=True, cls="vehicle",
               closing=8.0, n_settle=20):
    """Dung World Model o trang thai da hoi tu, TTC xap xi ttc_target."""
    wm = WorldModel()
    wm.update_from_can(speed)
    wm.update_road(road)
    wm.vehicle_health["abs"] = abs_health
    d_final = ttc_target * closing
    d0 = d_final + closing * wm.dt * (n_settle - 1)
    for k in range(n_settle):
        wm.update_from_detections([{"px": d0 - closing * wm.dt * k, "py": 0.0,
                                    "cls": cls, "confidence": conf}])
    wm.update_driver({"driver_state": driver, "p_drowsy": 0.9})
    wm.camera_ok = camera_ok
    return wm.snapshot()
