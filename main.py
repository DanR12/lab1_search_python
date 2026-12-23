import json
from pathlib import Path
import pandas as pd
from src.algorithms import FloorplanSolver
from src.environment import FloorplanEnvironment
from src.models import Block, Net

try:
    import yaml
except ImportError:
    yaml = None


def _parse_simple_yaml(text: str) -> dict:
    """Резервний парсер конфігурації на випадок відсутності пакета PyYAML."""
    result: dict = {}
    stack: list[tuple[int, dict]] = [(-1, result)]
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        key, _, val = line.strip().partition(":")
        val = val.strip()
        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if not val:
            new_dict: dict = {}
            parent[key] = new_dict
            stack.append((indent, new_dict))
        else:
            if val.isdigit():
                parent[key] = int(val)
            else:
                try:
                    parent[key] = float(val)
                except ValueError:
                    parent[key] = val.strip('"').strip("'")
    return result


def load_project_data(base_dir: Path) -> tuple[dict, dict]:
    """Завантажує конфігурацію кристала та вхідні дані блоків/з'єднань."""
    with open(base_dir / "config" / "config.yaml", "r", encoding="utf-8") as cfg_file:
        raw_cfg = cfg_file.read()
        config = yaml.safe_load(raw_cfg) if yaml is not None else _parse_simple_yaml(raw_cfg)
    with open(base_dir / "data" / "grid_map.json", "r", encoding="utf-8") as data_file:
        grid_data = json.load(data_file)
    return config, grid_data


def main() -> None:
    print("=" * 96)
    print("  ЛАБОРАТОРНА РОБОТА №1 (ВАРІАНТ 3): ОПТИМІЗАЦІЯ РОЗМІЩЕННЯ МОДУЛІВ FPGA/ASIC (FLOORPLANNING)")
    print("=" * 96 + "\n")

    base_dir = Path(__file__).resolve().parent
    config, grid_data = load_project_data(base_dir)

    blocks = [
        Block(block_id=b["id"], width=b["width"], height=b["height"])
        for b in grid_data["blocks"]
    ]
    nets = [
        Net(net_id=n["id"], blocks=tuple(n["blocks"]), weight=n["weight"])
        for n in grid_data["nets"]
    ]

    env = FloorplanEnvironment(
        chip_width=config["chip"]["width"],
        chip_height=config["chip"]["height"],
        blocks=blocks,
        nets=nets,
        area_weight=config["objective"]["area_weight"],
        hpwl_weight=config["objective"]["hpwl_weight"],
    )
    solver = FloorplanSolver(env)

    hc_cfg = config["algorithms"]["hill_climbing"]
    sa_cfg = config["algorithms"]["simulated_annealing"]
    astar_cfg = config["algorithms"]["astar"]

    results = [
        solver.solve_hill_climbing(max_iterations=hc_cfg["max_iterations"]),
        solver.solve_simulated_annealing(
            initial_temp=sa_cfg["initial_temp"],
            cooling_rate=sa_cfg["cooling_rate"],
            min_temp=sa_cfg["min_temp"],
            steps_per_temp=sa_cfg["steps_per_temp"],
            seed=sa_cfg["seed"],
        ),
        solver.solve_astar(max_expansions=astar_cfg["max_expansions"]),
    ]

    df = pd.DataFrame([r.__dict__ for r in results])
    df_display = df[
        [
            "algorithm",
            "path_cost",
            "bbox_area",
            "hpwl",
            "path_length",
            "nodes_expanded",
            "max_frontier_size",
            "execution_time_ms",
            "peak_memory_kb",
            "optimal",
        ]
    ].copy()
    df_display.columns = [
        "Алгоритм",
        "Вартість g(n)",
        "Площа",
        "HPWL",
        "Кроків",
        "Розкрито вузлів",
        "Max Черга",
        "Час (мс)",
        "Пам'ять (КБ)",
        "Оптимальність",
    ]
    df_display["Оптимальність"] = df_display["Оптимальність"].map({True: "Так", False: "Ні (евр.)"})

    print(df_display.to_string(index=False))

    print("\n" + "-" * 96)
    print("ТОПОЛОГІЯ РОЗМІЩЕННЯ БЛОКІВ НА КРИСТАЛІ (10x10):")
    print("-" * 96)
    for res in results:
        if res.success:
            print(
                f"\n>>> {res.algorithm} | g(n) = {res.path_cost} "
                f"(Площа = {res.bbox_area}, HPWL = {res.hpwl})"
            )
            print(env.render_ascii(res.best_state))


if __name__ == "__main__":
    main()
