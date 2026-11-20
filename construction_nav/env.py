"""Scene generation and the closed-loop construction-site simulation.

``generate_scene`` produces a static, reproducible worksite snapshot;
``ConstructionEnv`` advances it in time: heterogeneous agents follow their
two-station routes (transitioning between ``working`` and ``moving``), avoid one
another with **ORCA** reciprocal collision avoidance, and respect vision cones
and blindspots, while a single robot is driven by an external policy. The static
worksite also carries a :class:`~construction_nav.map.RoadMap`, which the
observation exposes for predictors and the planner uses for the off-road cost.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from construction_nav import config as C
from construction_nav.dynamics import step_agent, wrap_angle
from construction_nav.entities import Agent, Highway, Node, Robot, Scene
from construction_nav.map import RoadMap
from construction_nav.orca import combined_radius, orca_halfplane
from construction_nav.orca import solve as orca_solve
from construction_nav.graph import (
    adjacency,
    arc_lengths,
    build_mesh,
    place,
    place_station,
    point_on_polyline,
    project_arc_length,
    route_length,
    sample_in_disk,
    sample_in_square_ring,
    shortest_path,
)


# ---------------------------------------------------------------------------
# Scene generation
# ---------------------------------------------------------------------------


def generate_scene(
    seed: int = 0,
    num_agents: int = C.DEFAULT_AGENTS,
    arena: float = C.ARENA_SIZE,
    n_human_stations: int | None = None,
    n_vehicle_stations: int | None = None,
    n_junctions: int = C.N_JUNCTIONS,
    radius_floor: float = 0.0,
) -> Scene:
    """Generate a representative static worksite snapshot per Section 3.

    ``num_agents`` counts the non-robot agents (M). Workstation counts default
    to the smallest number that gives every agent its own start station; pass
    ``n_human_stations`` / ``n_vehicle_stations`` to override, but they must
    still be large enough.
    """
    if n_junctions < 2:
        raise ValueError("n_junctions must be >= 2 to form a shared junction mesh")
    if not C.MIN_AGENTS <= num_agents <= C.MAX_AGENTS:
        raise ValueError(
            f"num_agents must be in [{C.MIN_AGENTS}, {C.MAX_AGENTS}] "
            "(6-20 entities including the robot)"
        )

    rng = np.random.default_rng(seed)
    layout = C.Layout.for_arena(arena, radius_floor=radius_floor)
    center = np.full(2, arena / 2.0)
    junction_radius = C.JUNCTION_RADIUS_FRAC * arena

    # Kind split, then enough workstations for distinct spawn stations. The
    # robot occupies one human workstation, hence ``n_humans + 1``.
    n_vehicles = min(
        max(1, int(round(num_agents * C.VEHICLE_FRACTION))), num_agents - 1
    )
    n_humans = num_agents - n_vehicles
    if n_human_stations is None:
        n_human_stations = max(C.N_HUMAN_STATIONS, n_humans + 1)
    if n_vehicle_stations is None:
        n_vehicle_stations = max(C.N_VEHICLE_STATIONS, n_vehicles)
    if n_human_stations < 2 or n_vehicle_stations < 2:
        raise ValueError("each kind needs >= 2 workstations for agents to cycle between")
    if n_human_stations < n_humans + 1:
        raise ValueError(
            "n_human_stations must cover every human plus the robot's station"
        )
    if n_vehicle_stations < n_vehicles:
        raise ValueError("n_vehicle_stations must cover every vehicle")

    nodes: list[Node] = []

    # 1. Neutral interior junctions.
    junction_idx: list[int] = []
    j_positions: list[np.ndarray] = []
    for _ in range(n_junctions):
        pos = place(
            rng,
            lambda: sample_in_disk(rng, center, junction_radius),
            j_positions,
            layout.junction_min_sep,
        )
        junction_idx.append(len(nodes))
        j_positions.append(pos)
        nodes.append(Node(kind=None, role="junction", pos=pos))

    # 2. Junction mesh: spanning tree + extra loop edges, all shared.
    highways = build_mesh(
        junction_idx,
        np.array([n.pos for n in nodes]),
        n_extra=max(0, n_junctions - 1),
        width=layout.shared_highway_width,
    )

    # 3. Peripheral workstation leaves, each attached by one spoke.
    workstation_specs = [("human", n_human_stations), ("vehicle", n_vehicle_stations)]
    stations_by_kind: dict[str, list[np.ndarray]] = {"human": [], "vehicle": []}
    for kind, count in workstation_specs:
        width = (
            layout.human_highway_width if kind == "human"
            else layout.vehicle_highway_width
        )
        other = "vehicle" if kind == "human" else "human"
        for _ in range(count):
            pos = place_station(
                rng,
                lambda: sample_in_square_ring(
                    rng, arena, C.STATION_INNER_FRAC, C.STATION_MARGIN_FRAC
                ),
                j_positions,
                stations_by_kind[kind],
                stations_by_kind[other],
                same_sep=layout.station_min_sep,
                cross_sep=layout.spawn_clearance,
                node_clearance=layout.node_clearance,
            )
            idx = len(nodes)
            nodes.append(Node(kind=kind, role="workstation", pos=pos))
            stations_by_kind[kind].append(pos)
            nearest = min(
                junction_idx,
                key=lambda j: float(np.linalg.norm(pos - nodes[j].pos)),
            )
            highways.append(
                Highway(
                    u=idx,
                    v=nearest,
                    access=C.HUMAN if kind == "human" else C.VEHICLE,
                    width=width,
                )
            )

    # 4. Static snapshot (zones were removed: high-risk ground is now the
    #    off-highway area only, drawn as a hazard hatch).
    scene = Scene(
        arena_size=arena,
        nodes=nodes,
        highways=highways,
        seed=seed,
        n_human_stations=n_human_stations,
        n_vehicle_stations=n_vehicle_stations,
        n_junctions=n_junctions,
        layout=layout,
    )

    # 4. Robot: shuttle between the two farthest-apart human workstations.
    human_ws = scene.station_indices("human")
    vehicle_ws = scene.station_indices("vehicle")
    adj_human = adjacency(scene, "human")
    adj_vehicle = adjacency(scene, "vehicle")

    pairs = [
        (float(np.linalg.norm(nodes[a].pos - nodes[b].pos)), a, b)
        for i, a in enumerate(human_ws)
        for b in human_ws[i + 1 :]
    ]
    _, start, goal = max(pairs)
    leg_one = shortest_path(adj_human, start, goal)
    if leg_one is None:
        raise RuntimeError("no robot route between human workstations")
    # Second goal: the human workstation *farthest from the first goal*, so the
    # second leg crosses the site instead of retracing the first. The start is
    # excluded -- it is always a candidate (the pair above is a diameter) and
    # choosing it would just send the robot back the way it came. Trials run
    # until both goals are visited, which gives the crowd time to interact.
    second = max(
        (float(np.linalg.norm(nodes[s].pos - nodes[goal].pos)), s)
        for s in human_ws
        if s not in (goal, start)
    )[1]
    leg_two = shortest_path(adj_human, goal, second)
    if leg_two is None:
        raise RuntimeError("no robot route between the two goals")
    pts = np.array([nodes[i].pos for i in leg_one])
    heading = (pts[1] - pts[0]) / np.linalg.norm(pts[1] - pts[0])
    scene.robot_route = leg_one
    scene.robot_pos = pts[0].copy()
    scene.robot_heading = heading
    scene.goal_node = goal
    scene.robot_goals = [goal, second]
    scene.robot_itinerary = list(leg_one) + list(leg_two[1:])

    # 5. Agents: two same-kind workstations each, shortest route across the mesh.
    kinds = ["vehicle"] * n_vehicles + ["human"] * n_humans
    rng.shuffle(kinds)
    berth_count: dict[int, int] = {}

    used_start: dict[str, set[int]]
    used_start = {"human": {start}, "vehicle": set()}  # robot occupies its human station
    for kind in kinds:
        stations = vehicle_ws if kind == "vehicle" else human_ws
        adj = adj_vehicle if kind == "vehicle" else adj_human

        # Prefer an unoccupied start station so no two agents spawn coincident;
        # the partner station is likewise spread out when possible.
        free_starts = [s for s in stations if s not in used_start[kind]]
        start_pool = free_starts or list(stations)
        a = int(rng.choice(start_pool))
        partners = [s for s in stations if s != a]
        free_partners = [s for s in partners if s not in used_start[kind]]
        b = int(rng.choice(free_partners or partners))
        used_start[kind].add(a)

        route = shortest_path(adj, a, b)
        if route is None:
            raise RuntimeError("no route between same-kind workstations")
        radii = layout.radii[kind]
        # Two agents may share a destination station; give each a berth beside
        # the spoke so they stand clear of each other, on the corridor.
        berth_a = berth_count.get(a, 0)
        berth_b = berth_count.get(b, 0)
        berth_count[a] = berth_a + 1
        berth_count[b] = berth_b + 1
        scene.agents.append(
            _make_spaced_agent(
                rng, scene, kind, a, b, route, radii, layout, berth_a, berth_b
            )
        )

    scene.road_map = RoadMap.from_scene(scene)
    _validate_scene(scene)
    return scene


# ---------------------------------------------------------------------------
# Agent construction helpers
# ---------------------------------------------------------------------------


def berth_position(
    scene: Scene, station: int, slot: int, lateral: float, max_lateral: float
) -> np.ndarray:
    """Point beside ``station`` for berth ``slot``, still inside the corridor.

    Slot 0 is the node itself; later slots alternate either side of the station
    spoke, so several agents sharing a destination stand shoulder to shoulder
    rather than stacking. The offset is capped by ``max_lateral`` so it stays on
    the walkable corridor.
    """
    base = scene.nodes[station].pos
    if slot <= 0 or lateral <= 0.0:
        return base.copy()
    inward = None
    for highway in scene.highways:
        if station in (highway.u, highway.v):
            other = highway.v if highway.u == station else highway.u
            direction = scene.nodes[other].pos - base
            length = float(np.linalg.norm(direction))
            if length > 1e-9:
                inward = direction / length
            break
    if inward is None:
        return base.copy()
    normal = np.array([-inward[1], inward[0]])
    sign = 1.0 if slot % 2 == 1 else -1.0
    step = (slot + 1) // 2
    # A station can sit near the arena boundary, where a lateral berth would land
    # outside the site -- and the agent would walk out after it. Cap the offset at
    # whatever keeps it inside.
    arena = float(scene.arena_size)
    edge = 0.02 * arena
    reach = float("inf")
    for axis in (0, 1):
        component = float(normal[axis])
        if component > 1e-9:
            reach = min(reach, (arena - edge - float(base[axis])) / component)
        elif component < -1e-9:
            reach = min(reach, (edge - float(base[axis])) / component)
    magnitude = min(step * lateral, max_lateral, max(reach, 0.0))
    return base + sign * magnitude * normal


def berth_geometry(kind: str, radii: dict, layout: C.Layout) -> tuple[float, float]:
    """``(lateral spacing, cap)`` for berths: separate bodies, stay on the corridor."""
    width = (
        layout.vehicle_highway_width if kind == "vehicle" else layout.human_highway_width
    )
    half = width / 2.0
    # Berths stay well inside the corridor: the arrival itself can be a little
    # off the centreline, so the berth must leave room for that.
    return min(0.4 * half, 2.0 * float(radii["D_S"])), 0.5 * half


def _make_agent(
    rng: np.random.Generator,
    scene: Scene,
    kind: str,
    a: int,
    b: int,
    route: list[int],
    radii: dict,
    layout: C.Layout,
    berth_a: int = 0,
    berth_b: int = 0,
) -> Agent:
    points = np.array([scene.nodes[i].pos for i in route])
    state = "working" if rng.random() < C.WORKING_PROBABILITY else "moving"

    # Agents always spawn at their (distinct) start station ``a`` so no two
    # agents of a kind begin coincident; moving agents start near that station.
    if state == "working":
        lateral, cap = berth_geometry(kind, radii, layout)
        pos = berth_position(scene, a, berth_a, lateral, cap)
        heading = points[1] - points[0]
    else:
        cum, _ = arc_lengths(points)
        s = rng.uniform(0.05, 0.45) * cum[-1]
        pos, heading = point_on_polyline(points, s)

    norm = np.linalg.norm(heading)
    if norm > 1e-9:
        heading = heading / norm
    else:
        ang = rng.uniform(0, 2 * np.pi)
        heading = np.array([np.cos(ang), np.sin(ang)])

    agent = Agent(
        kind=kind,
        pos=np.asarray(pos),
        heading=heading,
        state=state,
        D_S=radii["D_S"],
        D_C=radii["D_C"],
        station_a=a,
        station_b=b,
        route=list(route),
        berth_a=berth_a,
        berth_b=berth_b,
        nominal_speed=layout.vehicle_speed if kind == "vehicle" else layout.human_speed,
    )
    _prime_agent_dynamics(rng, agent, scene)
    return agent


def _prime_agent_dynamics(rng: np.random.Generator, agent: Agent, scene: Scene) -> None:
    """Initialize the working/moving state machine for a freshly built agent."""
    a, b = agent.station_a, agent.station_b
    pa, pb = scene.nodes[a].pos, scene.nodes[b].pos
    # Which end is the agent at (only meaningful when working)?
    at_a = float(np.linalg.norm(agent.pos - pa)) <= float(np.linalg.norm(agent.pos - pb))

    if agent.state == "working":
        agent.at_station = a if at_a else b
        agent.target_station = b if at_a else a
        agent.dwell_remaining = float(rng.uniform(*C.DWELL_RANGE))
    else:
        # Moving: head toward whichever endpoint is farther away.
        agent.at_station = b if at_a else a
        agent.target_station = b if at_a else a
        agent.dwell_remaining = 0.0
        agent.trip_route = _trip(agent, scene)

    agent.speed = agent.nominal_speed
    agent.history = [agent.pos.copy()]


def _trip(agent: Agent, scene: Scene) -> list[int]:
    """Node route from the agent's current station to its target station."""
    if agent.route and agent.route[0] == agent.at_station:
        return list(agent.route)
    if agent.route and agent.route[-1] == agent.at_station:
        return list(reversed(agent.route))
    adj = adjacency(scene, agent.kind)
    path = shortest_path(adj, agent.at_station, agent.target_station)
    return path or list(agent.route)


def _deterministic_direction(i: int, j: int) -> np.ndarray:
    """A repeatable unit vector for an exactly coincident pair.

    Two agents can land on the same point (a shared berth, a saturating
    constraint). The separation direction has to be chosen without any geometry
    to work from, so derive it from the pair's indices -- deterministic, and
    different for different pairs so a pile-up does not all move the same way.
    """
    angle = 2.0 * np.pi * ((7 * i + 13 * j) % 16) / 16.0
    return np.array([np.cos(angle), np.sin(angle)])


def _spawn_margins(scene: Scene, kind: str, pos: np.ndarray) -> tuple[float, float]:
    """Closest distance to (opposite kind, same kind) at a candidate spawn.

    The robot is human-like, so for a human agent it counts as same-kind, and
    for a vehicle it counts as opposite-kind.
    """
    same = [float(np.linalg.norm(pos - ag.pos)) for ag in scene.agents if ag.kind == kind]
    cross = [float(np.linalg.norm(pos - ag.pos)) for ag in scene.agents if ag.kind != kind]
    robot_gap = float(np.linalg.norm(pos - scene.robot_pos))
    if kind == "human":
        same.append(robot_gap)
    else:
        cross.append(robot_gap)
    return (
        min(cross) if cross else float("inf"),
        min(same) if same else float("inf"),
    )


def _make_spaced_agent(
    rng: np.random.Generator,
    scene: Scene,
    kind: str,
    a: int,
    b: int,
    route: list[int],
    radii: dict,
    layout: C.Layout,
    berth_a: int = 0,
    berth_b: int = 0,
) -> Agent:
    best: Agent | None = None
    best_score = -float("inf")
    same_sep = 0.5 * layout.station_min_sep
    for _ in range(C.SPAWN_TRIES):
        candidate = _make_agent(
            rng, scene, kind, a, b, route, radii, layout, berth_a, berth_b
        )
        cross, same = _spawn_margins(scene, kind, candidate.pos)
        if cross >= layout.spawn_clearance and same >= same_sep:
            return candidate
        score = min(cross - layout.spawn_clearance, same - same_sep)
        if score > best_score:
            best_score = score
            best = candidate
    assert best is not None
    return best


def _validate_scene(scene: Scene) -> None:
    arena = scene.arena_size
    layout = scene.layout or C.Layout.for_arena(arena)
    hubs = scene.junction_indices()
    human_ws = scene.station_indices("human")
    vehicle_ws = scene.station_indices("vehicle")
    assert len(human_ws) == scene.n_human_stations, "wrong number of human workstations"
    assert len(vehicle_ws) == scene.n_vehicle_stations, "wrong number of vehicle workstations"
    assert len(hubs) == scene.n_junctions, "wrong number of junctions"
    assert scene.num_humans >= 1 and scene.num_vehicles >= 1, "need heterogeneous agents"
    assert any(h.access == C.SHARED for h in scene.highways), "need shared corridors"
    assert any(h.access != C.SHARED for h in scene.highways), "need restricted corridors"

    for h in scene.highways:
        if scene.nodes[h.u].role == "junction" and scene.nodes[h.v].role == "junction":
            assert h.access == C.SHARED, "junction mesh corridors must be shared"

    # Agents must not start on top of each other or the robot. Opposite-kind
    # pairs (and any agent vs the robot) are held to the full cross-kind buffer.
    for i, ag in enumerate(scene.agents):
        assert np.linalg.norm(ag.pos - scene.robot_pos) > 1e-6, "agent spawned on the robot"
        for other in scene.agents[i + 1:]:
            assert np.linalg.norm(ag.pos - other.pos) > 1e-6, "agents spawned coincident"
            if ag.kind != other.kind:
                assert np.linalg.norm(ag.pos - other.pos) >= layout.spawn_clearance * 0.5, (
                    "human and vehicle agents start too close"
                )

    degree = {i: 0 for i in range(len(scene.nodes))}
    for h in scene.highways:
        degree[h.u] += 1
        degree[h.v] += 1
    for ws in human_ws + vehicle_ws:
        assert degree[ws] == 1, "workstation must be a degree-1 leaf"

    for kind, stations, adj in (
        ("human", human_ws, adjacency(scene, "human")),
        ("vehicle", vehicle_ws, adjacency(scene, "vehicle")),
    ):
        seen = {stations[0]}
        stack = [stations[0]]
        while stack:
            u = stack.pop()
            for v, _ in adj[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        assert all(s in seen for s in stations), f"{kind} network is disconnected"

    for agent in scene.agents:
        assert agent.route and agent.route[0] != agent.route[-1]
    assert scene.robot_route

    for node in scene.nodes:
        assert np.all(node.pos >= 0.0) and np.all(node.pos <= arena), "node outside arena"
    for agent in scene.agents:
        assert np.all(agent.pos >= 0.0) and np.all(agent.pos <= arena), "agent outside arena"


# ---------------------------------------------------------------------------
# Observation container
# ---------------------------------------------------------------------------


@dataclass
class Observation:
    """Everything a predictor / planner needs at one timestep."""

    t: float
    agent_pos: np.ndarray                 # (M, 2)
    agent_theta: np.ndarray               # (M,)
    agent_kind: list[str]
    agent_state: list[str]
    histories: np.ndarray                 # (M, T, 2) padded to HISTORY_STEPS
    robot_pos: np.ndarray                 # (2,)
    robot_theta: float
    robot_history: np.ndarray             # (T, 2)
    arena: float = C.ARENA_SIZE           # site side length, metres (for scaling)
    road_map: RoadMap | None = None       # explicit road/off-road geometry


# ---------------------------------------------------------------------------
# Closed-loop environment
# ---------------------------------------------------------------------------


@dataclass
class StepInfo:
    """Per-step bookkeeping returned by :meth:`ConstructionEnv.step`."""

    t: float
    robot_reached_goal: bool
    min_h_S: float                        # min over agents of Eq. (2) hard term
    min_h_C: float                        # min over agents of Eq. (2) safe term
    collision: bool                       # any h_S < 0 this step
    froze: bool                           # robot commanded ~zero while not done
    offroad_integral: float = 0.0         # accumulated road-margin deficit (m*s)
    offroad_time: float = 0.0             # seconds spent off-road


@dataclass
class ConstructionEnv:
    """Advance a :class:`Scene` in time with heterogeneous agents."""

    scene: Scene
    dt: float = C.DT
    use_avoidance: bool = True
    social_fallback: bool = True
    seed: int | None = None
    rng: np.random.Generator = field(init=False)
    robot: Robot = field(init=False)
    layout: C.Layout = field(init=False)
    t: float = field(init=False, default=0.0)
    # accumulated performance logs (Eq. (3))
    travel_time: float = field(init=False, default=0.0)
    freeze_time: float = field(init=False, default=0.0)
    intrusion_integral: float = field(init=False, default=0.0)
    offroad_integral: float = field(init=False, default=0.0)
    offroad_time: float = field(init=False, default=0.0)
    n_collision_steps: int = field(init=False, default=0)
    # One count per agent per contact episode: incremented only when an agent
    # enters the hard radius, not on every step it stays inside it.
    n_collision_events: int = field(init=False, default=0)
    _contact: np.ndarray = field(init=False, default_factory=lambda: np.zeros(0, bool))
    robot_trajectory: list[np.ndarray] = field(init=False, default_factory=list)
    agent_trajectories: list[list[np.ndarray]] = field(init=False, default_factory=list)

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.scene.seed if self.seed is None else self.seed)
        self.layout = self.scene.resolved_layout
        if self.scene.road_map is None:
            self.scene.road_map = RoadMap.from_scene(self.scene)
        self.robot = Robot(
            pos=self.scene.robot_pos.copy(),
            heading=self.scene.robot_heading.copy(),
            goal=self.scene.goal_pos.copy(),
            route=list(self.scene.robot_route),
            goal_node=self.scene.goal_node,
            goals=list(self.scene.robot_goals),
            D_S=self.layout.robot_radii["D_S"],
            D_C=self.layout.robot_radii["D_C"],
        )
        self._reset_logs()

    # -- setup ------------------------------------------------------------

    def _reset_logs(self) -> None:
        self.t = 0.0
        self.travel_time = 0.0
        self.freeze_time = 0.0
        self.intrusion_integral = 0.0
        self.offroad_integral = 0.0
        self.offroad_time = 0.0
        self.n_collision_steps = 0
        self.n_collision_events = 0
        self._contact = np.zeros(len(self.scene.agents), dtype=bool)
        self.robot.history = [self.robot.pos.copy()]
        self.robot_trajectory = [self.robot.pos.copy()]
        for agent in self.scene.agents:
            agent.history = [agent.pos.copy()]
        self.agent_trajectories = [[a.pos.copy()] for a in self.scene.agents]

    def reset(self, seed: int | None = None) -> Observation:
        if seed is not None:
            self.seed = seed
            self.rng = np.random.default_rng(seed)
        self._reset_logs()
        return self.observe()

    # -- observation ------------------------------------------------------

    def observe(self) -> Observation:
        hist_len = C.HISTORY_STEPS
        m = len(self.scene.agents)
        histories = np.zeros((m, hist_len, 2))
        for i, agent in enumerate(self.scene.agents):
            h = agent.history[-hist_len:]
            pad = hist_len - len(h)
            histories[i, :pad] = h[0]
            histories[i, pad:] = np.array(h)

        rh = self.robot.history[-hist_len:]
        pad = hist_len - len(rh)
        robot_history = np.zeros((hist_len, 2))
        robot_history[:pad] = rh[0]
        robot_history[pad:] = np.array(rh)

        return Observation(
            t=self.t,
            agent_pos=np.array([a.pos for a in self.scene.agents]),
            agent_theta=np.array([a.theta for a in self.scene.agents]),
            agent_kind=[a.kind for a in self.scene.agents],
            agent_state=[a.state for a in self.scene.agents],
            histories=histories,
            robot_pos=self.robot.pos.copy(),
            robot_theta=self.robot.theta,
            robot_history=robot_history,
            arena=self.scene.arena_size,
            road_map=self.scene.road_map,
        )

    # -- stepping ---------------------------------------------------------

    def step(self, robot_cmd: tuple[float, float] | None = None) -> StepInfo:
        """Advance one timestep.

        ``robot_cmd`` is ``(v, omega)``; when ``None`` a built-in goal-seeking
        built-in path follower is used (handy for demos and the baseline).

        Agents update in two phases -- snapshot, then command -- so every ORCA
        constraint is built from the same state. Ticking them sequentially would
        let later agents react to earlier agents' *new* velocities and break the
        reciprocity guarantee.
        """
        if robot_cmd is None:
            robot_cmd = self.default_robot_command()
        v, omega = robot_cmd
        v = float(np.clip(v, 0.0, self.layout.robot_speed))
        omega = float(np.clip(omega, -C.ROBOT_MAX_OMEGA, C.ROBOT_MAX_OMEGA))
        # Agents see the robot's command for this step; it integrates after them.
        self.robot.speed = v

        snapshot = self.agent_snapshot()
        for agent in self.scene.agents:
            self.tick_agent(agent, snapshot=snapshot)
        self.contain_agents()
        if self.social_fallback:
            self.resolve_agent_overlaps()

        from construction_nav.dynamics import unicycle_step

        self.robot.pos, theta = unicycle_step(
            self.robot.pos, self.robot.theta, v, omega, self.dt
        )
        self.robot.heading = np.array([np.cos(theta), np.sin(theta)])
        self.robot.speed = v
        self.robot.omega = omega

        return self.log_step(v)

    def agent_snapshot(self) -> dict[str, object]:
        """Frozen agent poses/velocities/radii used to build ORCA constraints."""
        agents = self.scene.agents
        return {
            "pos": np.array([a.pos for a in agents], dtype=float).reshape(-1, 2),
            "vel": np.array(
                [a.speed * np.array([np.cos(a.theta), np.sin(a.theta)]) for a in agents],
                dtype=float,
            ).reshape(-1, 2),
            "D_S": np.array([a.D_S for a in agents], dtype=float),
            "kind": [a.kind for a in agents],
        }

    def log_step(self, robot_speed: float) -> StepInfo:
        """Record the current state and accumulate the Eq. (3) cost terms.

        Shared by :meth:`step` and the Robotarium bridge, which owns the actual
        integration but still needs identical bookkeeping.
        """
        self.robot.history.append(self.robot.pos.copy())
        self.robot_trajectory.append(self.robot.pos.copy())
        for i, agent in enumerate(self.scene.agents):
            agent.history.append(agent.pos.copy())
            self.agent_trajectories[i].append(agent.pos.copy())

        h_S_all = self._h_S_all()
        violating = h_S_all < 0.0
        min_h_S = float(h_S_all.min()) if h_S_all.size else float("inf")
        min_h_C = min(
            (self._h_C(self.robot.pos, a.pos, a.D_C) for a in self.scene.agents),
            default=float("inf"),
        )
        collision = bool(violating.any())
        self.n_collision_steps += int(collision)
        # A contact *episode* starts where an agent crosses into the hard radius;
        # staying inside it for ten steps is still one event.
        self.n_collision_events += int(np.count_nonzero(violating & ~self._contact))
        self._contact = violating
        self.intrusion_integral += float(np.sum(self._intrusions()) * self.dt)

        road_margin = C.ROAD_MARGIN_FRAC * self.scene.arena_size
        if self.scene.road_map is not None and self.scene.road_map.has_geometry:
            on_road_margin = float(
                self.scene.road_map.road_margin(self.robot.pos[None, :])[0]
            )
        else:
            on_road_margin = float("inf")
        offroad_excess = max(0.0, road_margin - on_road_margin)
        self.offroad_integral += offroad_excess * self.dt
        self.offroad_time += self.dt * float(offroad_excess > 0.0)

        reached = self._robot_reached_goal()
        froze = (not reached) and robot_speed < 1e-3
        self.freeze_time += self.dt * float(froze)
        self.travel_time += self.dt * float(not reached)

        self.t += self.dt
        return StepInfo(
            t=self.t,
            robot_reached_goal=reached,
            min_h_S=min_h_S,
            min_h_C=min_h_C,
            collision=collision,
            froze=froze,
            offroad_integral=self.offroad_integral,
            offroad_time=self.offroad_time,
        )

    # -- external-state sync (Robotarium bridge) --------------------------

    def sync_agent_states(
        self, positions: np.ndarray, thetas: np.ndarray
    ) -> None:
        """Overwrite agent poses with externally integrated (Robotarium) state."""
        for i, agent in enumerate(self.scene.agents):
            agent.pos = np.asarray(positions[i], dtype=float).copy()
            agent.heading = np.array([np.cos(thetas[i]), np.sin(thetas[i])])
            agent.pos = np.clip(agent.pos, 0.0, self.scene.arena_size)

    def sync_robot_state(
        self, pos: np.ndarray, theta: float, speed: float | None = None
    ) -> None:
        self.robot.pos = np.asarray(pos, dtype=float).copy()
        self.robot.heading = np.array([np.cos(theta), np.sin(theta)])
        if speed is not None:
            self.robot.speed = float(speed)

    # -- agents -----------------------------------------------------------

    def tick_agent(
        self,
        agent: Agent,
        integrate: bool = True,
        snapshot: dict[str, object] | None = None,
    ) -> tuple[float, float]:
        """Advance one agent, or (with ``integrate=False``) only compute its command.

        Returns the unicycle command ``(v, omega)`` the agent executes, where
        ``omega`` is the curvature-equivalent turn rate for bicycle vehicles.
        Using ``integrate=False`` lets an external integrator (the Robotarium)
        own the agent's motion while this class owns its behaviour.
        """
        if agent.state == "working":
            agent.dwell_remaining -= self.dt
            agent.speed = 0.0
            agent.omega = 0.0
            if agent.dwell_remaining <= 0.0:
                self._begin_trip(agent)
            return 0.0, 0.0

        route = self._route_command(agent)
        if route is None or agent.state == "working":
            # ``_route_command`` detected arrival this step and snapped the agent
            # onto the station; nothing to integrate.
            agent.speed = 0.0
            agent.omega = 0.0
            return 0.0, 0.0
        preferred, max_turn = route

        if self.use_avoidance:
            target = self._avoidance_velocity(agent, preferred, snapshot)
            if self.social_fallback:
                target = self._contact_fallback(agent, target, snapshot)
        else:
            target = preferred

        speed = float(np.clip(np.linalg.norm(target), 0.0, agent.nominal_speed))
        # Steer toward the avoidance velocity; if it vanished, keep turning
        # toward the route so the agent can never get stuck facing the wrong way.
        direction = target if speed > 1e-6 else preferred
        heading_error = wrap_angle(
            float(np.arctan2(direction[1], direction[0])) - agent.theta
        )
        # A unicycle/bicycle can only move along its heading, so a velocity the
        # steering cannot realise must not be driven at full speed. Scale by how
        # much of it is achievable within one step's turn budget; otherwise a
        # saturated-steering vehicle creeps straight into what it is turning from.
        if agent.kind == "vehicle":
            max_step = (
                agent.nominal_speed * np.tan(max_turn) / self.layout.wheelbase
            ) * self.dt
        else:
            max_step = max_turn * self.dt
        residual = max(0.0, abs(heading_error) - max_step)
        realisable = float(np.cos(min(residual, 0.5 * np.pi)))
        if agent.kind == "vehicle":
            # A bicycle cannot steer at zero speed, so scaling the speed to zero
            # would deadlock it mid-turn. Keep a crawl instead.
            realisable = max(realisable, 0.5)
        speed *= realisable
        turn = C.HEADING_GAIN * heading_error

        if agent.kind == "vehicle":
            agent.steer = float(np.clip(turn, -max_turn, max_turn))
            agent.omega = float(speed * np.tan(agent.steer) / self.layout.wheelbase)
        else:
            agent.omega = float(np.clip(turn, -max_turn, max_turn))

        if integrate:
            agent.pos, theta = step_agent(
                agent.pos, agent.theta, agent.kind, speed, turn, self.dt,
                self.layout.wheelbase, max_turn,
            )
            agent.heading = np.array([np.cos(theta), np.sin(theta)])
        agent.speed = speed
        return agent.speed, agent.omega

    def _begin_trip(self, agent: Agent) -> None:
        agent.at_station, agent.target_station = agent.target_station, agent.at_station
        agent.state = "moving"
        agent.trip_route = _trip(agent, self.scene)

    def _route_command(self, agent: Agent) -> tuple[np.ndarray, float] | None:
        """Preferred (holonomic) velocity for the agent's route this step.

        Returns ``(v_pref, max_turn)``, or ``None`` when the agent arrives at its
        station this step (which flips it to ``"working"``). Pure pursuit sets
        the direction; the unicycle/bicycle steering limit is applied later, so
        ORCA can shift the direction freely before it is projected onto the
        vehicle kinematics.
        """
        points = np.array([self.scene.nodes[i].pos for i in agent.trip_route])
        # End the polyline at the agent's berth (beside the station, still inside
        # the corridor) so it walks there instead of being teleported on arrival.
        station = agent.trip_route[-1]
        slot = agent.berth_a if station == agent.station_a else agent.berth_b
        lateral, cap = berth_geometry(agent.kind, {"D_S": agent.D_S}, self.layout)
        points[-1] = berth_position(self.scene, station, slot, lateral, cap)
        total = route_length(points)
        s = project_arc_length(points, agent.pos)

        # Arrival: near the end *along the route*, physically close to the berth,
        # and actually on the corridor. The arc-length test alone would let an
        # agent that is metres to the side of the final segment "arrive".
        nearby = point_on_polyline(points, s)[0]
        lateral = float(np.linalg.norm(agent.pos - nearby))
        close_along = total - s <= self.layout.arrival_radius
        close_across = (
            float(np.linalg.norm(agent.pos - points[-1]))
            <= self.layout.arrival_radius
        )
        on_corridor = lateral <= 0.5 * self.layout.arrival_radius
        max_turn = C.VEHICLE_MAX_STEER if agent.kind == "vehicle" else C.HUMAN_MAX_OMEGA
        if close_along and close_across and on_corridor:
            if self._berth_is_occupied(agent):
                # Someone is still standing where this agent would settle: hold
                # position instead of stopping on top of them, and try again
                # once they move on.
                return np.zeros(2), float(max_turn)
            # Already on the corridor beside the berth: just stop, rather than
            # snapping onto a point (which read as a jump at station arrival).
            agent.state = "working"
            agent.at_station = station
            agent.dwell_remaining = float(self.rng.uniform(*C.DWELL_RANGE))
            return None

        target_pt, heading_dir = point_on_polyline(points, min(s + self.layout.lookahead, total))
        desired = target_pt - agent.pos
        norm = float(np.linalg.norm(desired))
        if norm < 1e-6:
            desired = heading_dir
        else:
            desired = desired / norm

        heading_error = wrap_angle(np.arctan2(desired[1], desired[0]) - agent.theta)
        align = max(0.0, float(np.cos(heading_error)))
        speed = agent.nominal_speed * (0.25 + 0.75 * align)
        return desired * speed, float(max_turn)

    def _berth_is_occupied(self, agent: Agent) -> bool:
        """Is another agent standing where ``agent`` would come to rest?

        Arrival no longer teleports onto the station, so without this check an
        agent can stop half a body-length from a worker already there. The
        margin is small -- neighbouring berths are far enough apart -- so only a
        genuine confrontation blocks the arrival.
        """
        for other in self.scene.agents:
            if other is agent:
                continue
            body = agent.D_S + other.D_S
            if float(np.linalg.norm(agent.pos - other.pos)) < body + 0.25 * body:
                return True
        return False

    def _avoidance_velocity(
        self,
        agent: Agent,
        preferred: np.ndarray,
        snapshot: dict[str, object] | None = None,
    ) -> np.ndarray:
        """ORCA velocity closest to ``preferred`` for one agent.

        Agents avoid every neighbour within ``orca_neighbor_dist``
        (full observability). The pair splits the recovery vector by
        ``C.ORCA_RESPONSIBILITY``: vehicles take 5 % against a human, so everyone
        else yields to them, while like kinds split 50/50. The robot joins a
        **human's** constraint set only when it is inside that human's field of
        view; **vehicles never avoid the robot**, so they hold their path.
        """
        snap = snapshot if snapshot is not None else self.agent_snapshot()
        pos_all = snap["pos"]
        vel_all = snap["vel"]
        ds_all = snap["D_S"]
        kinds = snap["kind"]
        layout = self.layout
        margin = layout.orca_safety_margin
        horizon = C.ORCA_TIME_HORIZON
        own_weight = C.ORCA_RESPONSIBILITY[agent.kind]

        constraints: list[tuple[np.ndarray, float]] = []
        self_index = next(
            k for k, candidate in enumerate(self.scene.agents) if candidate is agent
        )
        # ORCA is built around the agent's *current* velocity, not the preferred
        # one: `u` is the minimum change needed from where it is now.
        own_vel = vel_all[self_index]
        for i in range(len(self.scene.agents)):
            if i == self_index:
                continue
            if float(np.linalg.norm(pos_all[i] - agent.pos)) > layout.orca_neighbor_dist:
                continue
            radius = combined_radius(agent.D_S, float(ds_all[i])) + margin
            # A stationary neighbour cannot reciprocate at all, so whoever is
            # moving takes the whole recovery -- otherwise a 5 %-responsibility
            # vehicle would drive straight through someone standing at a station.
            if float(np.linalg.norm(vel_all[i])) < 1e-6:
                share = 1.0
            else:
                other_weight = C.ORCA_RESPONSIBILITY[kinds[i]]
                share = own_weight / (own_weight + other_weight)
            constraint = orca_halfplane(
                agent.pos,
                own_vel,
                pos_all[i],
                vel_all[i],
                radius,
                horizon,
                self.dt,
                share=share,
                # Deterministic side choice for exactly collinear head-on pairs.
                tie_break=1.0 if self_index < i else -1.0,
            )
            if constraint is not None:
                constraints.append(constraint)

        if agent.kind == "human":
            gap = float(np.linalg.norm(self.robot.pos - agent.pos))
            if gap <= layout.orca_neighbor_dist and self.in_fov(agent, self.robot.pos):
                radius = max(agent.D_S, self.robot.D_S) + margin
                robot_vel = self.robot.speed * np.array(
                    [np.cos(self.robot.theta), np.sin(self.robot.theta)]
                )
                constraint = orca_halfplane(
                    agent.pos, own_vel, self.robot.pos, robot_vel, radius,
                    horizon, self.dt, share=0.5,
                )
                if constraint is not None:
                    constraints.append(constraint)

        return orca_solve(preferred, constraints, agent.nominal_speed)

    def _contact_fallback(
        self,
        agent: Agent,
        target: np.ndarray,
        snapshot: dict[str, object] | None = None,
    ) -> np.ndarray:
        """Short-range repulsion that engages only at body contact.

        ORCA reasons in velocity space over a 4 s horizon and can still let a
        pair drift inside ``D_S_i + D_S_j``: a vehicle with a 4.3 m turning
        circle, or two agents converging on the same station berth. Below that
        body radius an exponential social force is added on top of the ORCA
        velocity; above it the correction is *exactly* zero, so ordinary
        navigation remains pure ORCA.

        The robot is deliberately **not** included: robot-to-person contact is
        the quantity under evaluation, so it must not be silently suppressed.
        """
        snap = snapshot if snapshot is not None else self.agent_snapshot()
        pos_all = snap["pos"]
        vel_all = snap["vel"]
        ds_all = snap["D_S"]
        self_index = next(
            k for k, candidate in enumerate(self.scene.agents) if candidate is agent
        )
        decay = max(self.layout.social_force_decay, 1e-6)
        cap = C.SOCIAL_FORCE_MAX_MULT * agent.nominal_speed
        own_vel = vel_all[self_index]
        correction = np.zeros(2)
        for i in range(len(self.scene.agents)):
            if i == self_index:
                continue
            delta = agent.pos - pos_all[i]
            d = float(np.linalg.norm(delta))
            body = agent.D_S + float(ds_all[i])
            if d > 1e-9:
                direction = delta / d
            else:
                direction = _deterministic_direction(self_index, i)
            # A force that only switches on at contact is already a step too late
            # at dt = 0.5 s: a human and a vehicle close 0.6 m between decisions.
            # Widen the band by the distance the pair would cover this step, so
            # the fallback fires when contact is imminent rather than after it.
            closing = max(0.0, -float(np.dot(own_vel - vel_all[i], direction)))
            band = body + closing * self.dt
            if d >= band:
                continue
            # A stationary neighbour cannot step aside, so the moving agent takes
            # the whole correction -- the same rule as the ORCA split.
            share = 1.0 if float(np.linalg.norm(vel_all[i])) < 1e-6 else 0.5
            # ``exp(x) - 1`` is zero at the band edge, so the force switches on
            # smoothly instead of stepping from nothing to full strength.
            magnitude = (
                C.SOCIAL_FORCE_GAIN
                * agent.nominal_speed
                * float(np.expm1((band - d) / decay))
            )
            correction += share * magnitude * direction
        norm = float(np.linalg.norm(correction))
        if norm < 1e-9:
            return target
        if norm > cap:
            correction *= cap / norm
        return target + correction

    def contain_agents(self) -> None:
        """Keep every agent inside the arena.

        Agents have no wall in their ORCA set, so a constraint near the site edge
        can nudge one out and nothing brings it back -- it then drifts, and any
        later correction snaps it home from metres away. Clamping every step
        bounds the excursion at a single step, which is invisible.
        """
        limit = float(self.scene.arena_size)
        for agent in self.scene.agents:
            if np.any(agent.pos < 0.0) or np.any(agent.pos > limit):
                agent.pos = np.clip(agent.pos, 0.0, limit)

    def resolve_agent_overlaps(self) -> None:
        """Separate any agents still overlapping after integration.

        A velocity command cannot undo an exact coincidence, and a pair can be
        inside contact for part of a step. This sweep pushes overlapping pairs
        apart along the line joining them, leaving stationary agents where they
        stand, and repeats until the set is clean or the pass budget is spent.

        The *total* displacement of an agent is then capped at
        ``OVERLAP_MAX_PUSH_FRAC`` of what it would have travelled, so a deep
        overlap is recovered over a few steps rather than teleporting. The robot
        is excluded: robot-to-person contact is the quantity under evaluation.
        """
        agents = self.scene.agents
        if len(agents) < 2:
            return
        n = len(agents)
        origin = [a.pos.copy() for a in agents]
        for _ in range(C.OVERLAP_RELAX_ITERS):
            moved = False
            for i in range(n):
                for j in range(i + 1, n):
                    a, b = agents[i], agents[j]
                    delta = a.pos - b.pos
                    d = float(np.linalg.norm(delta))
                    body = a.D_S + b.D_S
                    if d >= body:
                        continue
                    direction = (
                        delta / d if d > 1e-9 else _deterministic_direction(i, j)
                    )
                    push = 0.5 * (body - d)
                    a_fixed = a.state == "working" or a.speed < 1e-6
                    b_fixed = b.state == "working" or b.speed < 1e-6
                    if a_fixed and not b_fixed:
                        b.pos = b.pos - 2.0 * push * direction
                    elif b_fixed and not a_fixed:
                        a.pos = a.pos + 2.0 * push * direction
                    else:
                        a.pos = a.pos + push * direction
                        b.pos = b.pos - push * direction
                    moved = True
            if not moved:
                break
        for idx, agent in enumerate(agents):
            shift = agent.pos - origin[idx]
            limit = C.OVERLAP_MAX_PUSH_FRAC * agent.nominal_speed * self.dt
            size = float(np.linalg.norm(shift))
            if size > limit:
                shift *= limit / size
                agent.pos = origin[idx] + shift
            agent.pos = np.clip(agent.pos, 0.0, self.scene.arena_size)

    # -- robot helpers ----------------------------------------------------

    def default_robot_command(self) -> tuple[float, float]:
        """Goal-seeking pure pursuit along the robot route (path following)."""
        points = np.array([self.scene.nodes[i].pos for i in self.robot.route])
        total = route_length(points)
        s = project_arc_length(points, self.robot.pos)
        target_pt, _ = point_on_polyline(points, min(s + self.layout.lookahead, total))
        desired = target_pt - self.robot.pos
        dist = float(np.linalg.norm(desired))
        if dist < 1e-3:
            return 0.0, 0.0
        desired = desired / dist
        err = wrap_angle(np.arctan2(desired[1], desired[0]) - self.robot.theta)
        align = max(0.0, float(np.cos(err)))
        v = self.layout.robot_speed * (0.25 + 0.75 * align)
        omega = float(np.clip(C.HEADING_GAIN * err, -C.ROBOT_MAX_OMEGA, C.ROBOT_MAX_OMEGA))
        if self._robot_reached_goal():
            return 0.0, 0.0
        return v, omega

    def _robot_reached_goal(self) -> bool:
        return float(np.linalg.norm(self.robot.pos - self.robot.goal)) <= self.layout.arrival_radius

    def advance_robot_goal(self) -> bool:
        """Move on to the next goal. Returns False when the run is complete.

        Trials keep the robot travelling until it has visited every goal, which
        is what gives the crowd time to produce real interactions.
        """
        self.robot.goals_reached += 1
        self.robot.goal_index += 1
        if self.robot.goal_index >= len(self.robot.goals):
            return False
        target = self.robot.goals[self.robot.goal_index]
        route = shortest_path(
            adjacency(self.scene, "human"), self.robot.goal_node, target
        )
        if route is None:  # pragma: no cover - the human network is connected
            return False
        self.robot.route = list(route)
        self.robot.goal_node = target
        self.robot.goal = self.scene.nodes[target].pos.copy()
        return True

    # -- safety / cost ----------------------------------------------------

    def _intrusions(self) -> np.ndarray:
        """Per-agent max(0, -h_C) (Eq. (3) integrand)."""
        return np.array(
            [
                max(0.0, -(self._h_C(self.robot.pos, a.pos, a.D_C)))
                for a in self.scene.agents
            ]
        )

    def _h_S_all(self) -> np.ndarray:
        """Per-agent hard-constraint residual ``h_S`` (negative = violated)."""
        return np.array(
            [self._h_S(self.robot.pos, a.pos, a.D_S) for a in self.scene.agents],
            dtype=float,
        )

    def _safety_terms(self) -> tuple[float, float]:
        h_S = self._h_S_all()
        h_C = [
            self._h_C(self.robot.pos, a.pos, a.D_C) for a in self.scene.agents
        ]
        return (
            float(h_S.min()) if h_S.size else float("inf"),
            min(h_C) if h_C else float("inf"),
        )

    @staticmethod
    def _h_S(p: np.ndarray, q: np.ndarray, D_S: float) -> float:
        return float(np.sum((p - q) ** 2) - D_S**2)

    @staticmethod
    def _h_C(p: np.ndarray, q: np.ndarray, D_C: float) -> float:
        return float(np.sum((p - q) ** 2) - D_C**2)

    # -- sensing ----------------------------------------------------------

    @staticmethod
    def _in_cone(
        pos: np.ndarray,
        theta: float,
        target: np.ndarray,
        half_angle: float,
        rng_range: float,
    ) -> bool:
        delta = target - pos
        d = float(np.linalg.norm(delta))
        if d > rng_range or d < 1e-6:
            return False
        ang = float(np.arctan2(delta[1], delta[0]))
        return abs(wrap_angle(ang - theta)) <= half_angle

    def in_fov(self, agent: Agent, target: np.ndarray) -> bool:
        return self._in_cone(agent.pos, agent.theta, target, C.FOV_HALF_ANGLE, self.layout.fov_range)

    def in_blindspot(self, agent: Agent, target: np.ndarray) -> bool:
        return self._in_cone(
            agent.pos,
            wrap_angle(agent.theta + np.pi),
            target,
            C.BLIND_HALF_ANGLE[agent.kind],
            self.layout.blind_range,
        )

