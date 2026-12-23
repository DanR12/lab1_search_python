from typing import Dict, Sequence
from src.models import Block, FloorplanState, Net, PlacedBlock


def compute_bbox_area(state: FloorplanState) -> float:
    """Обчислює площу мінімального охоплюючого прямокутника (Bounding Box)."""
    if not state:
        return 0.0
    min_x = min(b.x for b in state)
    min_y = min(b.y for b in state)
    max_x = max(b.x + b.width for b in state)
    max_y = max(b.y + b.height for b in state)
    return float((max_x - min_x) * (max_y - min_y))


def compute_hpwl(state: FloorplanState, nets: Sequence[Net]) -> float:
    """
    Обчислює Half-Perimeter Wire Length (HPWL) для всіх завершених з'єднань
    у поточному стані розміщення.
    """
    if not state:
        return 0.0

    placed_map: Dict[str, PlacedBlock] = {b.block_id: b for b in state}
    total_hpwl = 0.0

    for net in nets:
        if all(bid in placed_map for bid in net.blocks):
            centers = [placed_map[bid].center for bid in net.blocks]
            xs = [c[0] for c in centers]
            ys = [c[1] for c in centers]
            span_x = max(xs) - min(xs)
            span_y = max(ys) - min(ys)
            total_hpwl += net.weight * (span_x + span_y)

    return total_hpwl


def evaluate_floorplan_cost(
    state: FloorplanState,
    nets: Sequence[Net],
    area_weight: float = 1.0,
    hpwl_weight: float = 1.5,
) -> float:
    """Цільова функція вартості розміщення: g(n) = alpha * Area + beta * HPWL."""
    area = compute_bbox_area(state)
    hpwl = compute_hpwl(state, nets)
    return area_weight * area + hpwl_weight * hpwl


def admissible_floorplan_heuristic(
    state: FloorplanState,
    all_blocks: Sequence[Block],
    nets: Sequence[Net],
    area_weight: float = 1.0,
    hpwl_weight: float = 1.5,
) -> float:
    """
    Допустима (Admissible) евристична функція h(n) для A* Search.
    Оцінює нижню межу приросту площі кристала та мінімальну залишкову
    довжину з'єднань HPWL для ще не розміщених блоків: 0 <= h(n) <= h*(n).
    """
    placed_map: Dict[str, PlacedBlock] = {b.block_id: b for b in state}
    block_specs: Dict[str, Block] = {b.block_id: b for b in all_blocks}

    # 1. Нижня межа приросту площі обмежувального прямокутника
    current_bbox_area = compute_bbox_area(state)
    total_blocks_area = float(sum(b.area for b in all_blocks))
    min_remaining_area = max(0.0, total_blocks_area - current_bbox_area)

    # 2. Нижня межа залишкової довжини HPWL для незавершених ланцюгів
    min_remaining_hpwl = 0.0
    for net in nets:
        placed_in_net = [placed_map[bid] for bid in net.blocks if bid in placed_map]
        unplaced_in_net = [block_specs[bid] for bid in net.blocks if bid not in placed_map]

        if not unplaced_in_net:
            continue

        if len(placed_in_net) >= 2:
            xs = [b.center[0] for b in placed_in_net]
            ys = [b.center[1] for b in placed_in_net]
            partial_span = (max(xs) - min(xs)) + (max(ys) - min(ys))
            min_remaining_hpwl += net.weight * partial_span
        elif len(placed_in_net) == 1:
            p_blk = placed_in_net[0]
            p_min_dim = min(p_blk.width, p_blk.height)
            pair_bounds = [
                (p_min_dim + min(u_blk.width, u_blk.height)) / 2.0
                for u_blk in unplaced_in_net
            ]
            min_remaining_hpwl += net.weight * max(pair_bounds)
        elif len(unplaced_in_net) >= 2:
            min_dims = sorted(min(u.width, u.height) for u in unplaced_in_net)
            min_remaining_hpwl += net.weight * ((min_dims[0] + min_dims[1]) / 2.0)

    return area_weight * min_remaining_area + hpwl_weight * min_remaining_hpwl
