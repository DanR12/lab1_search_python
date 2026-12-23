from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass(frozen=True)
class Block:
    """Опис прямокутного функціонального IP-блоку FPGA/ASIC."""
    block_id: str
    width: int
    height: int

    @property
    def area(self) -> int:
        return self.width * self.height


@dataclass(frozen=True)
class Net:
    """Сигнальний ланцюг (net), що з'єднує підмножину блоків."""
    net_id: str
    blocks: Tuple[str, ...]
    weight: float = 1.0


@dataclass(frozen=True)
class PlacedBlock:
    """Розміщений на площині кристала блок із координатами та орієнтацією."""
    block_id: str
    x: int
    y: int
    width: int
    height: int
    rotated: bool = False

    @property
    def center(self) -> Tuple[float, float]:
        """Геометричний центр блоку для розрахунку HPWL."""
        return (self.x + self.width / 2.0, self.y + self.height / 2.0)


FloorplanState = Tuple[PlacedBlock, ...]


@dataclass(frozen=True)
class SearchNode:
    """Вузол дерева/графа пошуку у просторі станів розміщення."""
    state: FloorplanState
    parent: Optional["SearchNode"] = None
    action: Optional[str] = None
    g_cost: float = 0.0
    h_cost: float = 0.0

    @property
    def f_cost(self) -> float:
        return self.g_cost + self.h_cost

    def __lt__(self, other: "SearchNode") -> bool:
        return (self.f_cost, self.h_cost) < (other.f_cost, other.h_cost)


@dataclass
class SearchResult:
    """Метрики ефективності виконання алгоритму пошуку."""
    algorithm: str
    path_cost: float
    path_length: int
    nodes_expanded: int
    max_frontier_size: int
    execution_time_ms: float
    peak_memory_kb: float
    optimal: bool
    success: bool
    bbox_area: float = 0.0
    hpwl: float = 0.0
    best_state: FloorplanState = ()
