import random
from typing import List, Sequence, Set, Tuple
from src.heuristics import evaluate_floorplan_cost
from src.models import Block, FloorplanState, Net, PlacedBlock


class FloorplanEnvironment:
    """
    Середовище розміщення прямокутних блоків на площині кристала FPGA/ASIC.
    Реалізує перевірку обмежень, генерацію переходів простору станів та візуалізацію.
    """

    def __init__(
        self,
        chip_width: int,
        chip_height: int,
        blocks: Sequence[Block],
        nets: Sequence[Net],
        area_weight: float = 1.0,
        hpwl_weight: float = 1.5,
    ) -> None:
        self.chip_width = chip_width
        self.chip_height = chip_height
        # Сортування блоків за спаданням площі для ефективного конструктивного пошуку
        self.blocks: Tuple[Block, ...] = tuple(
            sorted(blocks, key=lambda b: b.area, reverse=True)
        )
        self.nets: Tuple[Net, ...] = tuple(nets)
        self.area_weight = area_weight
        self.hpwl_weight = hpwl_weight

    @staticmethod
    def _rects_overlap(a: PlacedBlock, b: PlacedBlock) -> bool:
        """Перевірка перетину двох прямокутників на площині."""
        return not (
            a.x + a.width <= b.x
            or b.x + b.width <= a.x
            or a.y + a.height <= b.y
            or b.y + b.height <= a.y
        )

    def is_valid_placement(self, state: FloorplanState, candidate: PlacedBlock) -> bool:
        """Перевіряє, чи не виходить блок за межі кристала і чи не перекриває інші блоки."""
        if (
            candidate.x < 0
            or candidate.y < 0
            or candidate.x + candidate.width > self.chip_width
            or candidate.y + candidate.height > self.chip_height
        ):
            return False

        return all(not self._rects_overlap(existing, candidate) for existing in state)

    def goal_test(self, state: FloorplanState) -> bool:
        """GoalTest(S): усі N блоків розміщені без виходу за межі та без перекриттів."""
        if len(state) != len(self.blocks):
            return False

        seen_ids: Set[str] = set()
        for i, blk in enumerate(state):
            if blk.block_id in seen_ids:
                return False
            seen_ids.add(blk.block_id)
            if not self.is_valid_placement(state[:i], blk):
                return False
        return True

    def get_constructive_actions(
        self, state: FloorplanState
    ) -> List[Tuple[FloorplanState, str, float]]:
        """
        Генерує допустимі переходи Result(S, A) -> S' для конструктивного A* Search
        методом граничних опорних точок (Corner-Point / Bottom-Left Packing).
        """
        idx = len(state)
        if idx >= len(self.blocks):
            return []

        block = self.blocks[idx]
        orientations = [(block.width, block.height, False)]
        if block.width != block.height:
            orientations.append((block.height, block.width, True))

        current_cost = evaluate_floorplan_cost(
            state, self.nets, self.area_weight, self.hpwl_weight
        )
        transitions: List[Tuple[FloorplanState, str, float]] = []

        for w, h, rotated in orientations:
            if idx == 0:
                # Фіксація першого блоку в (0, 0) усуває трансляційну симетрію
                cand_coords = [(0, 0)]
            else:
                xs: Set[int] = {0}
                ys: Set[int] = {0}
                for placed in state:
                    xs.add(placed.x + placed.width)
                    ys.add(placed.y + placed.height)
                    if placed.x - w >= 0:
                        xs.add(placed.x - w)
                    if placed.y - h >= 0:
                        ys.add(placed.y - h)
                cand_coords = [(x, y) for x in sorted(xs) for y in sorted(ys)]

            for x, y in cand_coords:
                candidate = PlacedBlock(
                    block_id=block.block_id,
                    x=x,
                    y=y,
                    width=w,
                    height=h,
                    rotated=rotated,
                )
                if self.is_valid_placement(state, candidate):
                    next_state = state + (candidate,)
                    next_cost = evaluate_floorplan_cost(
                        next_state, self.nets, self.area_weight, self.hpwl_weight
                    )
                    step_cost = max(0.0, next_cost - current_cost)
                    rot_tag = "R90" if rotated else "R0"
                    action = f"PLACE({block.block_id}@{x},{y},{rot_tag})"
                    transitions.append((next_state, action, step_cost))

        return transitions

    def create_initial_shelf_state(self) -> FloorplanState:
        """
        Створює початкове допустиме розміщення всіх блоків поличним алгоритмом (Shelf)
        для ітеративних методів локального пошуку (Hill Climbing, Simulated Annealing).
        """
        placed: List[PlacedBlock] = []
        cursor_x = 0
        cursor_y = 0
        row_height = 0

        for block in self.blocks:
            if cursor_x + block.width > self.chip_width:
                cursor_x = 0
                cursor_y += row_height
                row_height = 0

            candidate = PlacedBlock(
                block_id=block.block_id,
                x=cursor_x,
                y=cursor_y,
                width=block.width,
                height=block.height,
                rotated=False,
            )
            if not self.is_valid_placement(tuple(placed), candidate):
                raise ValueError(f"Неможливо розмістити блок {block.block_id} на кристалі.")

            placed.append(candidate)
            cursor_x += block.width
            row_height = max(row_height, block.height)

        return tuple(placed)

    def get_local_neighbors(self, state: FloorplanState) -> List[Tuple[FloorplanState, str]]:
        """
        Генерує окіл сусідніх повних розміщень через операції:
        1) SHIFT (зсув блоку); 2) ROTATE (поворот на 90°); 3) SWAP (обмін координат).
        """
        neighbors: List[Tuple[FloorplanState, str]] = []
        n = len(state)

        # 1. Операція SHIFT (зсув на +-1 або +-2 комірки)
        deltas = [(-1, 0), (1, 0), (0, -1), (0, 1), (-2, 0), (2, 0), (0, -2), (0, 2)]
        for i in range(n):
            blk = state[i]
            others = state[:i] + state[i + 1 :]
            for dx, dy in deltas:
                moved = PlacedBlock(
                    block_id=blk.block_id,
                    x=blk.x + dx,
                    y=blk.y + dy,
                    width=blk.width,
                    height=blk.height,
                    rotated=blk.rotated,
                )
                if self.is_valid_placement(others, moved):
                    new_state = state[:i] + (moved,) + state[i + 1 :]
                    neighbors.append((new_state, f"SHIFT({blk.block_id},{dx},{dy})"))

        # 2. Операція ROTATE (поворот прямокутного блоку на 90 градусів)
        for i in range(n):
            blk = state[i]
            if blk.width == blk.height:
                continue
            others = state[:i] + state[i + 1 :]
            rotated_blk = PlacedBlock(
                block_id=blk.block_id,
                x=blk.x,
                y=blk.y,
                width=blk.height,
                height=blk.width,
                rotated=not blk.rotated,
            )
            if self.is_valid_placement(others, rotated_blk):
                new_state = state[:i] + (rotated_blk,) + state[i + 1 :]
                neighbors.append((new_state, f"ROTATE({blk.block_id})"))

        # 3. Операція SWAP (обмін позиціями двох блоків)
        for i in range(n):
            for j in range(i + 1, n):
                b_i, b_j = state[i], state[j]
                others = tuple(state[k] for k in range(n) if k != i and k != j)
                new_i = PlacedBlock(b_i.block_id, b_j.x, b_j.y, b_i.width, b_i.height, b_i.rotated)
                new_j = PlacedBlock(b_j.block_id, b_i.x, b_i.y, b_j.width, b_j.height, b_j.rotated)
                if (
                    self.is_valid_placement(others, new_i)
                    and self.is_valid_placement(others + (new_i,), new_j)
                ):
                    state_list = list(state)
                    state_list[i] = new_i
                    state_list[j] = new_j
                    neighbors.append((tuple(state_list), f"SWAP({b_i.block_id},{b_j.block_id})"))

        return neighbors

    def get_random_neighbor(
        self, state: FloorplanState, rng: random.Random
    ) -> Tuple[FloorplanState, str]:
        """Вибирає випадковий допустимий сусідній стан для Simulated Annealing."""
        neighbors = self.get_local_neighbors(state)
        if not neighbors:
            return state, "NO_OP"
        return rng.choice(neighbors)

    def render_ascii(self, state: FloorplanState) -> str:
        """Візуалізує розміщення модулів на матриці кристала у вигляді ASCII-карти."""
        canvas = [["." for _ in range(self.chip_width)] for _ in range(self.chip_height)]
        symbols = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

        legend: List[str] = []
        for idx, blk in enumerate(state):
            ch = symbols[idx % len(symbols)]
            legend.append(f"{ch}={blk.block_id}({blk.width}x{blk.height}@[{blk.x},{blk.y}])")
            for dy in range(blk.height):
                for dx in range(blk.width):
                    canvas[blk.y + dy][blk.x + dx] = ch

        lines = ["   " + " ".join(str(x) for x in range(self.chip_width))]
        for y in range(self.chip_height - 1, -1, -1):
            lines.append(f"{y:2d} " + " ".join(canvas[y]))
        lines.append("Модулі: " + ", ".join(legend))
        return "\n".join(lines)
