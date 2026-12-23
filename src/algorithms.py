import heapq
import math
import random
import time
import tracemalloc
from typing import Dict, List
from src.environment import FloorplanEnvironment
from src.heuristics import (
    admissible_floorplan_heuristic,
    compute_bbox_area,
    compute_hpwl,
    evaluate_floorplan_cost,
)
from src.models import FloorplanState, SearchNode, SearchResult


class FloorplanSolver:
    """Клас порівняння алгоритмів оптимізації розміщення на кристалі (Hill Climbing, SA, A*)."""

    def __init__(self, env: FloorplanEnvironment) -> None:
        self.env = env

    def solve_hill_climbing(self, max_iterations: int = 200) -> SearchResult:
        """
        Алгоритм сходження на вершину (Steepest-Descent Hill Climbing).
        На кожному кроці переходить до найкращого сусіда; зупиняється в локальному мінімумі.
        """
        tracemalloc.start()
        start_time = time.perf_counter()

        try:
            current_state = self.env.create_initial_shelf_state()
            current_cost = evaluate_floorplan_cost(
                current_state, self.env.nets, self.env.area_weight, self.env.hpwl_weight
            )
            nodes_expanded = 0
            max_frontier = 1
            steps = 0

            for _ in range(max_iterations):
                neighbors = self.env.get_local_neighbors(current_state)
                nodes_expanded += 1
                max_frontier = max(max_frontier, len(neighbors))

                best_neighbor = current_state
                best_cost = current_cost

                for next_state, _ in neighbors:
                    cost = evaluate_floorplan_cost(
                        next_state, self.env.nets, self.env.area_weight, self.env.hpwl_weight
                    )
                    if cost < best_cost:
                        best_cost = cost
                        best_neighbor = next_state

                if best_cost < current_cost:
                    current_state = best_neighbor
                    current_cost = best_cost
                    steps += 1
                else:
                    # Досягнуто локального оптимуму
                    break

            exec_time_ms = (time.perf_counter() - start_time) * 1000.0
            _, peak_mem = tracemalloc.get_traced_memory()

            return SearchResult(
                algorithm="Hill Climbing",
                path_cost=round(current_cost, 2),
                path_length=steps,
                nodes_expanded=nodes_expanded,
                max_frontier_size=max_frontier,
                execution_time_ms=round(exec_time_ms, 3),
                peak_memory_kb=round(peak_mem / 1024.0, 2),
                optimal=False,
                success=self.env.goal_test(current_state),
                bbox_area=compute_bbox_area(current_state),
                hpwl=round(compute_hpwl(current_state, self.env.nets), 2),
                best_state=current_state,
            )
        finally:
            tracemalloc.stop()

    def solve_simulated_annealing(
        self,
        initial_temp: float = 120.0,
        cooling_rate: float = 0.92,
        min_temp: float = 0.1,
        steps_per_temp: int = 25,
        seed: int = 42,
    ) -> SearchResult:
        """
        Алгоритм імітації відпалу (Simulated Annealing).
        Використовує ймовірнісне прийняття гірших станів exp(-dE / T) для виходу
        з локальних мінімумів простору розміщень.
        """
        tracemalloc.start()
        start_time = time.perf_counter()
        rng = random.Random(seed)

        try:
            current_state = self.env.create_initial_shelf_state()
            current_cost = evaluate_floorplan_cost(
                current_state, self.env.nets, self.env.area_weight, self.env.hpwl_weight
            )
            best_state = current_state
            best_cost = current_cost

            temp = initial_temp
            nodes_expanded = 0
            accepted_steps = 0
            # SA зберігає в пам'яті лише поточний та найкращий стани (O(1) frontier)
            max_frontier = 2

            while temp > min_temp:
                for _ in range(steps_per_temp):
                    next_state, _ = self.env.get_random_neighbor(current_state, rng)
                    nodes_expanded += 1
                    next_cost = evaluate_floorplan_cost(
                        next_state, self.env.nets, self.env.area_weight, self.env.hpwl_weight
                    )
                    delta_e = next_cost - current_cost

                    if delta_e <= 0.0 or rng.random() < math.exp(-delta_e / temp):
                        current_state = next_state
                        current_cost = next_cost
                        accepted_steps += 1
                        if current_cost < best_cost:
                            best_cost = current_cost
                            best_state = current_state

                temp *= cooling_rate

            exec_time_ms = (time.perf_counter() - start_time) * 1000.0
            _, peak_mem = tracemalloc.get_traced_memory()

            return SearchResult(
                algorithm="Simulated Annealing",
                path_cost=round(best_cost, 2),
                path_length=accepted_steps,
                nodes_expanded=nodes_expanded,
                max_frontier_size=max_frontier,
                execution_time_ms=round(exec_time_ms, 3),
                peak_memory_kb=round(peak_mem / 1024.0, 2),
                optimal=False,
                success=self.env.goal_test(best_state),
                bbox_area=compute_bbox_area(best_state),
                hpwl=round(compute_hpwl(best_state, self.env.nets), 2),
                best_state=best_state,
            )
        finally:
            tracemalloc.stop()

    def solve_astar(self, max_expansions: int = 50000) -> SearchResult:
        """
        Інформований пошук A* (A-Star Search) із допустимою евристикою HPWL + Area.
        Послідовно розміщує блоки на кристалі, гарантуючи знаходження глобального оптимуму.
        """
        tracemalloc.start()
        start_time = time.perf_counter()

        try:
            start_state: FloorplanState = ()
            h_start = admissible_floorplan_heuristic(
                start_state,
                self.env.blocks,
                self.env.nets,
                self.env.area_weight,
                self.env.hpwl_weight,
            )
            start_node = SearchNode(state=start_state, g_cost=0.0, h_cost=h_start)

            open_set: List[SearchNode] = [start_node]
            best_g: Dict[FloorplanState, float] = {start_state: 0.0}
            nodes_expanded = 0
            max_frontier = 1

            while open_set and nodes_expanded < max_expansions:
                max_frontier = max(max_frontier, len(open_set))
                curr = heapq.heappop(open_set)

                if curr.g_cost > best_g.get(curr.state, float("inf")):
                    continue

                nodes_expanded += 1

                if self.env.goal_test(curr.state):
                    exec_time_ms = (time.perf_counter() - start_time) * 1000.0
                    _, peak_mem = tracemalloc.get_traced_memory()
                    return SearchResult(
                        algorithm="A* Search (HPWL)",
                        path_cost=round(curr.g_cost, 2),
                        path_length=len(curr.state),
                        nodes_expanded=nodes_expanded,
                        max_frontier_size=max_frontier,
                        execution_time_ms=round(exec_time_ms, 3),
                        peak_memory_kb=round(peak_mem / 1024.0, 2),
                        optimal=True,
                        success=True,
                        bbox_area=compute_bbox_area(curr.state),
                        hpwl=round(compute_hpwl(curr.state, self.env.nets), 2),
                        best_state=curr.state,
                    )

                for next_state, action, step_cost in self.env.get_constructive_actions(curr.state):
                    tentative_g = curr.g_cost + step_cost
                    if tentative_g < best_g.get(next_state, float("inf")):
                        best_g[next_state] = tentative_g
                        h_val = admissible_floorplan_heuristic(
                            next_state,
                            self.env.blocks,
                            self.env.nets,
                            self.env.area_weight,
                            self.env.hpwl_weight,
                        )
                        child = SearchNode(
                            state=next_state,
                            parent=curr,
                            action=action,
                            g_cost=tentative_g,
                            h_cost=h_val,
                        )
                        heapq.heappush(open_set, child)

            exec_time_ms = (time.perf_counter() - start_time) * 1000.0
            _, peak_mem = tracemalloc.get_traced_memory()
            return SearchResult(
                algorithm="A* Search (HPWL)",
                path_cost=float("inf"),
                path_length=0,
                nodes_expanded=nodes_expanded,
                max_frontier_size=max_frontier,
                execution_time_ms=round(exec_time_ms, 3),
                peak_memory_kb=round(peak_mem / 1024.0, 2),
                optimal=False,
                success=False,
            )
        finally:
            tracemalloc.stop()
