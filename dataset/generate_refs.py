import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.tsp import canonicalize_tour

try:
    from ortools.constraint_solver import routing_enums_pb2, pywrapcp
    HAS_ORTOOLS = True
except ImportError:
    HAS_ORTOOLS = False

SEEDS = {"train": 42, "val": 1234, "test": 4321}


def compute_distance_matrix(coords):
    diff = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]
    return np.sqrt(np.sum(diff ** 2, axis=-1))


def tour_length(tour, dist_matrix):
    rolled = np.roll(tour, -1)
    return float(dist_matrix[tour, rolled].sum())


def nearest_neighbor(dist_matrix, start=0):
    n = dist_matrix.shape[0]
    unvisited = set(range(n))
    tour = [start]
    unvisited.remove(start)
    while unvisited:
        current = tour[-1]
        nxt = min(unvisited, key=lambda j: dist_matrix[current, j])
        tour.append(nxt)
        unvisited.remove(nxt)
    return np.array(tour, dtype=np.int64)


def two_opt(tour, dist_matrix, max_iter=1000):
    tour = np.asarray(tour, dtype=np.int64).copy()
    n = len(tour)
    improved = True
    iteration = 0
    while improved and iteration < max_iter:
        improved = False
        iteration += 1
        for i in range(n - 1):
            j_start = i + 2
            j_end = n if i > 0 else n - 1
            for j in range(j_start, j_end):
                a, b = tour[i], tour[i + 1]
                c, d = tour[j], tour[(j + 1) % n]
                delta = dist_matrix[a, c] + dist_matrix[b, d] - dist_matrix[a, b] - dist_matrix[c, d]
                if delta < -1e-12:
                    tour[i + 1 : j + 1] = tour[i + 1 : j + 1][::-1]
                    improved = True
    return tour


def solve_ortools(dist_matrix, time_limit_sec=2):
    n = dist_matrix.shape[0]
    scale = 1_000_000
    manager = pywrapcp.RoutingIndexManager(n, 1, 0)
    routing = pywrapcp.RoutingModel(manager)

    def distance_callback(from_index, to_index):
        i = manager.IndexToNode(from_index)
        j = manager.IndexToNode(to_index)
        return int(dist_matrix[i, j] * scale)

    transit_callback_index = routing.RegisterTransitCallback(distance_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)
    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    params.time_limit.seconds = int(time_limit_sec)
    solution = routing.SolveWithParameters(params)
    if solution is None:
        raise RuntimeError("OR-Tools failed")

    index = routing.Start(0)
    tour = []
    while not routing.IsEnd(index):
        tour.append(manager.IndexToNode(index))
        index = solution.Value(routing.NextVar(index))
    tour = np.array(tour, dtype=np.int64)
    return tour, tour_length(tour, dist_matrix)


def multi_start_two_opt(dist_matrix, n_starts=10, max_iter=1000, seed=0):
    rng = np.random.default_rng(seed)
    n = dist_matrix.shape[0]
    best_tour, best_len = None, np.inf
    starts = [0]
    if n_starts > 1:
        starts.extend(rng.integers(0, n, size=n_starts - 1).tolist())
    for start in starts:
        init = nearest_neighbor(dist_matrix, start=start)
        tour = two_opt(init, dist_matrix, max_iter=max_iter)
        length = tour_length(tour, dist_matrix)
        if length < best_len:
            best_tour, best_len = tour, length
    return best_tour, best_len


def solve_reference(coords, method="2opt", time_limit_sec=2, n_starts=10, seed=0):
    dist = compute_distance_matrix(coords)
    if method == "ortools":
        return solve_ortools(dist, time_limit_sec=time_limit_sec)
    return multi_start_two_opt(dist, n_starts=n_starts, seed=seed)


def save_reference(name, split, method, time_limit_sec=2, n_starts=10):
    tour_path = f"{name}_{split}_ref_tours.npy"
    len_path = f"{name}_{split}_ref_lengths.npy"
    try:
        tours = np.load(tour_path)
        lengths = np.load(len_path)
        print(f"SKIP {tour_path} (exists)")
        return
    except FileNotFoundError:
        pass

    data = np.load(f"{name}_{split}.npy")
    seed = SEEDS[split]
    tours, lengths = [], []
    for idx in tqdm(range(len(data)), desc=f"{name}_{split}"):
        tour, length = solve_reference(
            data[idx], method=method, time_limit_sec=time_limit_sec, n_starts=n_starts, seed=seed + idx
        )
        tour = canonicalize_tour(tour)
        tours.append(tour)
        lengths.append(length)
    np.save(tour_path, np.stack(tours))
    np.save(len_path, np.array(lengths, dtype=np.float64))
    print(f"SAVED {tour_path}, {len_path}")


if __name__ == "__main__":
    plan = [
        ("tsp20", "test", "ortools", 2, 10),
        ("tsp20", "val", "ortools", 1, 10),
        ("tsp20", "train", "2opt", 2, 10),
        ("tsp50", "test", "2opt", 2, 20),
        ("tsp50", "val", "2opt", 2, 20),
        ("tsp50", "train", "2opt", 2, 10),
        ("tsp100", "test", "2opt", 2, 20),
        ("tsp100", "val", "2opt", 2, 20),
        ("tsp100", "train", "2opt", 2, 10),
    ]
    for name, split, method, tl, ns in plan:
        if method == "ortools" and not HAS_ORTOOLS:
            method = "2opt"
        save_reference(name, split, method, time_limit_sec=tl, n_starts=ns)
