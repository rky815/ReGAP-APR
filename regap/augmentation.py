from __future__ import annotations

import numpy as np


def _sample_node_fraction_set(rng: np.random.Generator, num_nodes: int, frac_lo: float, frac_hi: float) -> np.ndarray:


    if rng.random() < 0.5:
        k = 1
    else:
        frac = rng.uniform(frac_lo, frac_hi) if frac_hi > frac_lo else frac_lo
        k = max(1, int(round(frac * num_nodes)))
    k = min(k, num_nodes)
    return rng.choice(num_nodes, size=k, replace=False)


def _plant_block(hidden: np.ndarray, rng: np.random.Generator, node: int, t_total: int, lengths: list[int]) -> None:
    length = int(rng.choice(lengths))
    length = min(length, t_total)
    start_max = t_total - length
    start = int(rng.integers(0, start_max + 1)) if start_max > 0 else 0
    hidden[start : start + length, node] = True


def _plant_long_gap(hidden: np.ndarray, rng: np.random.Generator, node: int, t_total: int,
                     duration_min_h: float, duration_max_h: float) -> float:


    log_lo, log_hi = np.log(duration_min_h), np.log(duration_max_h)
    duration_sampled = float(np.exp(rng.uniform(log_lo, log_hi)))
    duration = int(round(duration_sampled))
    duration = max(1, min(duration, t_total))
    start_max = t_total - duration
    start = int(rng.integers(0, start_max + 1)) if start_max > 0 else 0
    hidden[start : start + duration, node] = True
    return duration_sampled


def generate_epoch_synthetic_mask(
    t_total: int,
    num_nodes: int,
    rng: np.random.Generator,
    short_lengths: list[int] = [6, 12, 18, 24],
    n_short_single_events: int = 300,
    n_short_multi_events: int = 250,
    multi_frac_range: tuple[float, float] = (0.0, 0.5),
    n_long_single_events: int = 60,
    long_duration_range_h: tuple[float, float] = (1.0, 750.0),
    n_whole_station_events: int = 8,
    whole_station_coverage: float = 0.97,
) -> tuple[np.ndarray, list[float]]:


    hidden = np.zeros((t_total, num_nodes), dtype=bool)
    long_durations: list[float] = []

    for _ in range(n_short_single_events):
        node = int(rng.integers(0, num_nodes))
        _plant_block(hidden, rng, node, t_total, short_lengths)

    for _ in range(n_short_multi_events):
        nodes = _sample_node_fraction_set(rng, num_nodes, multi_frac_range[0], multi_frac_range[1])
        for node in nodes:
            _plant_block(hidden, rng, int(node), t_total, short_lengths)

    for _ in range(n_long_single_events):
        node = int(rng.integers(0, num_nodes))
        d = _plant_long_gap(hidden, rng, node, t_total, long_duration_range_h[0], long_duration_range_h[1])
        long_durations.append(d)

    if n_whole_station_events > 0:
        stations = rng.choice(num_nodes, size=min(n_whole_station_events, num_nodes), replace=False)
        coverage_len = int(round(t_total * whole_station_coverage))
        for node in stations:
            start_max = t_total - coverage_len
            start = int(rng.integers(0, start_max + 1)) if start_max > 0 else 0
            hidden[start : start + coverage_len, node] = True

    return hidden, long_durations


def generate_fixed_validation_mask(
    t_total: int,
    num_nodes: int,
    seed: int,
    short_lengths: list[int] = [6, 12, 18, 24],
    n_short_single_events: int = 150,
    n_short_multi_events: int = 100,
    multi_frac_range: tuple[float, float] = (0.0, 0.5),
    n_long_single_events: int = 40,
    long_duration_range_h: tuple[float, float] = (1.0, 750.0),
    n_whole_station_events: int = 6,
    whole_station_coverage: float = 0.97,
) -> np.ndarray:


    rng = np.random.default_rng(seed)
    hidden, _ = generate_epoch_synthetic_mask(
        t_total, num_nodes, rng, short_lengths, n_short_single_events, n_short_multi_events,
        multi_frac_range, n_long_single_events, long_duration_range_h, n_whole_station_events, whole_station_coverage,
    )
    return hidden


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    hidden, durations = generate_epoch_synthetic_mask(t_total=5528, num_nodes=95, rng=rng)
    frac_hidden = hidden.mean()
    print(f"frac hidden: {frac_hidden:.4f}")
    print(f"n long events: {len(durations)}, p50={np.percentile(durations,50):.1f}h p95={np.percentile(durations,95):.1f}h p99={np.percentile(durations,99):.1f}h max={max(durations):.1f}h")
