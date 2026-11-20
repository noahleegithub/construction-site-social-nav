"""Bridge to the Robotarium simulator.

The construction worksite (tens of metres) is mapped by a uniform scale into the
Robotarium's 3.2 m x 2.0 m arena. Every entity -- the robot and all ``M`` agents
-- is instantiated as a Robotarium unicycle robot; agents are driven by the same
route-following + ORCA avoidance controller used in :mod:`construction_nav.env`,
and bicycle vehicles are represented by their curvature-equivalent turn rate
(``omega = v tan(delta) / L``). The Robotarium therefore owns all integration and
validates collisions / boundaries via ``debug()``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from construction_nav import config as C
from construction_nav.entities import Scene
from construction_nav.env import ConstructionEnv
from construction_nav.robotarium.arena import RobotariumTransform


@dataclass
class RobotariumResult:
    """Outcome of a Robotarium run."""

    reached_goal: bool
    t: float
    steps: int
    n_collision_steps: int                 # from our metrics (site frame)
    robotarium_poses: np.ndarray           # (3, N, T) raw Robotarium poses
    site_trajectories: np.ndarray          # (N, T, 2) in construction metres
    validation: dict = field(default_factory=dict)


def run_robotarium_trial(
    scene: Scene,
    planner=None,
    max_steps: int = 4000,
    show_figure: bool = False,
    sim_in_real_time: bool = False,
    barrier_mode: str = "all",
    skip_initialization: bool | None = None,
    report_errors: bool = False,
    overlay: Callable | None = None,
) -> RobotariumResult:
    """Run one construction-site trial on the Robotarium.

    ``planner`` is a callable ``(env) -> (v, omega)`` in construction units; the
    default is the environment's built-in goal-seeking controller.

    ``overlay`` is an optional callable ``(axes, transform, scene)`` used to draw
    the worksite into the simulator's figure. The Robotarium projects that figure
    onto the arena floor, so this is how the site appears on the testbed. It is
    only applied when a figure was actually created; drawing failures are warned
    about rather than raised.

    ``barrier_mode`` controls the Robotarium's control-barrier-certificate safety
    filter: ``"all"`` (default) filters every robot -- correct because on the
    physical testbed the agents are GRITSbots too -- ``"robot"`` filters only the
    navigator, and ``"none"`` disables it.

    ``report_errors`` calls the platform's end-of-script report (``debug()``, or
    the older ``call_at_scripts_end()``) before returning. Hardware submissions
    should set it to ``True``; local demos leave it off to keep their output
    unchanged.
    """
    import rps.robotarium as robotarium
    from rps.utilities.barrier_certificates import create_uni_barrier_certificate

    if barrier_mode not in {"all", "robot", "none"}:
        raise ValueError("barrier_mode must be 'all', 'robot', or 'none'")

    n_agents = len(scene.agents)
    n_robots = 1 + n_agents
    transform = RobotariumTransform(scene.arena_size)

    # Initial conditions in Robotarium units (robot first, then agents).
    site_pos = np.vstack([scene.robot_pos[None, :], np.array([a.pos for a in scene.agents])])
    thetas = np.concatenate(
        [[np.arctan2(scene.robot_heading[1], scene.robot_heading[0])],
         [a.theta for a in scene.agents]]
    )
    ic = np.zeros((3, n_robots))
    ic[:2, :] = transform.to_robotarium(site_pos).T
    ic[2, :] = thetas

    if skip_initialization is None:
        skip_initialization = C.ROBOTARIUM_SKIP_INITIALIZATION

    rps = _construct_robotarium(
        robotarium.Robotarium,
        {
            "number_of_robots": n_robots,
            "initial_conditions": ic,
            "show_figure": show_figure,
            "sim_in_real_time": sim_in_real_time,
            "skip_initialization": skip_initialization,
        },
    )
    if overlay is not None:
        _draw_overlay(rps, overlay, transform, scene)
    barrier = create_uni_barrier_certificate() if barrier_mode != "none" else None

    # The Robotarium owns time (TIME_STEP); keep the environment in sync.
    env = ConstructionEnv(scene, dt=rps.TIME_STEP)

    poses_log: list[np.ndarray] = []
    site_log: list[np.ndarray] = []
    reached = False

    # Robotarium requires get_poses() before every step().
    poses = rps.get_poses()
    _sync(env, poses, transform)
    poses_log.append(poses.copy())
    site_log.append(transform.to_site(poses[:2, :].T))

    for _ in range(max_steps):
        # 1. Commands in construction units.
        if planner is None:
            robot_cmd = env.default_robot_command()
        else:
            robot_cmd = planner(env)
        # Agents build their ORCA constraints from one frozen snapshot, and need
        # the robot's velocity for this step to treat it as a moving neighbour.
        env.robot.speed = float(robot_cmd[0])
        snapshot = env.agent_snapshot()
        agent_cmds = [
            env.tick_agent(a, integrate=False, snapshot=snapshot)
            for a in env.scene.agents
        ]

        # 2. Assemble Robotarium unicycle velocities (2 x N).
        U = np.zeros((2, n_robots))
        U[0, 0] = robot_cmd[0] * transform.scale
        U[1, 0] = robot_cmd[1]
        for m, (v, omega) in enumerate(agent_cmds):
            U[0, m + 1] = v * transform.scale
            U[1, m + 1] = omega

        # 3. Optional barrier certificate. On hardware every agent is a physical
        #    robot, so "all" (default) keeps the whole swarm collision-free; the
        #    navigator's command is what our planner contributes.
        if barrier is not None:
            U_safe = barrier(U.copy(), poses)
            if barrier_mode == "all":
                U = U_safe
            else:  # "robot"
                U[:, 0] = U_safe[:, 0]

        # 4. Integrate on the Robotarium and read the new state.
        rps.set_velocities(np.arange(n_robots), U)
        rps.step()
        poses = rps.get_poses()
        poses_log.append(poses.copy())
        site_log.append(transform.to_site(poses[:2, :].T))

        _sync(env, poses, transform, robot_speed=float(robot_cmd[0]))
        info = env.log_step(robot_speed=robot_cmd[0])
        if info.robot_reached_goal:
            reached = True
            break

    # Stop every robot before handing control back to the platform. On hardware
    # this prevents the last commanded velocity from continuing after the script
    # exits (the local simulator simply records the zero command).
    rps.set_velocities(np.arange(n_robots), np.zeros((2, n_robots)))

    if report_errors:
        _report_errors(rps)

    validation = _validation(rps)

    return RobotariumResult(
        reached_goal=reached,
        t=env.t,
        steps=len(poses_log),
        n_collision_steps=env.n_collision_steps,
        robotarium_poses=np.stack(poses_log, axis=2),
        site_trajectories=np.stack(site_log, axis=1),
        validation=validation,
    )


def _construct_robotarium(cls, kwargs: dict):
    """Build the simulator, falling back to a headless run if the figure fails.

    Figure creation happens before the initialization phase, so retrying without
    a figure is safe. A broken display backend (e.g. the portal's partial
    Matplotlib installation) must not lose the experiment data.
    """
    try:
        return cls(**kwargs)
    except Exception as exc:  # noqa: BLE001 - the display failure is platform-specific
        if not kwargs.get("show_figure"):
            raise
        warnings.warn(
            "Robotarium figure unavailable "
            f"({type(exc).__name__}: {exc}); running without the arena-floor "
            "display.",
            RuntimeWarning,
        )
        headless = dict(kwargs)
        headless["show_figure"] = False
        return cls(**headless)


def _draw_overlay(rps, overlay: Callable, transform, scene) -> None:
    """Apply ``overlay`` to the simulator's axes, if it created one."""
    axes = getattr(rps, "_axes_handle", None)
    if axes is None:
        return
    try:
        overlay(axes, transform, scene)
    except Exception as exc:  # noqa: BLE001 - rendering must not abort the run
        warnings.warn(
            "Arena-floor overlay could not be drawn "
            f"({type(exc).__name__}: {exc}); continuing without it.",
            RuntimeWarning,
        )


def _sync(
    env: ConstructionEnv,
    poses: np.ndarray,
    transform: RobotariumTransform,
    robot_speed: float | None = None,
) -> None:
    site = transform.to_site(poses[:2, :].T)   # (N, 2)
    thetas = poses[2, :]
    env.sync_robot_state(site[0], float(thetas[0]), speed=robot_speed)
    env.sync_agent_states(site[1:], thetas[1:])


def _report_errors(rps) -> None:
    """Ask the Robotarium to print its end-of-script validation report.

    The current simulator exposes ``debug()``; older releases used
    ``call_at_scripts_end()``. Support both so a submission works on either
    version of the platform.
    """
    debug = getattr(rps, "debug", None)
    if callable(debug):
        debug()
        return
    legacy = getattr(rps, "call_at_scripts_end", None)
    if callable(legacy):
        legacy()


def _validation(rps) -> dict:
    """Extract the Robotarium's own collision / boundary validation counters."""
    errors = getattr(rps, "_errors", {}) or {}
    return {
        "robots_too_close": int(errors.get("robots_too_close", 0)),
        "robots_outside_boundaries": int(errors.get("robots_outside_boundaries", 0)),
        "exceeded_actuator_limits": int(errors.get("exceeded_actuator_limits", 0)),
    }
