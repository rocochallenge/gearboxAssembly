"""Opt-in solver budget for faster R1Pro, R1 Lite and PiPER simulation."""


def use_fast_physics(cfg):
    """Reduce robot solver iterations without changing the timestep or sensors.

    The default robot assets retain their original 128/128 iteration budget.
    Copy before editing so other environments and subsequent configs retain
    their own settings. This profile changes numerical contact resolution;
    seating must be evaluated independently for each robot and profile.
    """
    if cfg.robot_bundle.name not in ("r1_pro", "r1_lite", "piper"):
        raise ValueError("--fast_physics is supported only for r1_pro, r1_lite and piper robot bundles")

    cfg.robot_cfg = cfg.robot_cfg.copy()
    for props in (cfg.robot_cfg.spawn.rigid_props, cfg.robot_cfg.spawn.articulation_props):
        props.solver_position_iteration_count = 32
        props.solver_velocity_iteration_count = 8
