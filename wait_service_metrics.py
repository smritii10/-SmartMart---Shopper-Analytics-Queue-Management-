"""
Waiting & Service Time Metrics Tracker
========================================
Measures average waiting time and average service time per customer at a
multi-counter billing hall, using a proper discrete-event simulation so the
numbers are exact (not just inferred from aggregate queue length).

Definitions
-----------
- Waiting time  = time from customer arrival until a counter becomes free
                  and starts serving them.
- Service time  = time from when service starts until the transaction
                  finishes at the counter.
- Time in system = waiting time + service time.

The tracker keeps a full per-customer log plus rolling-window averages, so
you can watch these metrics evolve over the day (e.g. wait times spiking
during a lunchtime rush) and not just get one flat daily average.
"""

import heapq
import math
import os
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np


@dataclass
class Customer:
    id: int
    arrival_time: float
    counter_id: Optional[int] = None
    service_start_time: Optional[float] = None
    service_end_time: Optional[float] = None

    @property
    def wait_time(self) -> float:
        return self.service_start_time - self.arrival_time

    @property
    def service_time(self) -> float:
        return self.service_end_time - self.service_start_time

    @property
    def time_in_system(self) -> float:
        return self.service_end_time - self.arrival_time


class MetricsTracker:
    """Records completed customers and computes average / percentile
    waiting and service times, both overall and in a rolling window."""

    def __init__(self, rolling_window: int = 20):
        self.rolling_window = rolling_window
        self.customers: List[Customer] = []
        # (time, wait, service) samples in completion order, for time-series plots
        self.timeline: List[tuple] = []

    def record(self, customer: Customer):
        self.customers.append(customer)
        self.timeline.append((customer.service_end_time, customer.wait_time, customer.service_time))

    def _values(self, attr: str, last_n: Optional[int] = None) -> np.ndarray:
        pool = self.customers[-last_n:] if last_n else self.customers
        return np.array([getattr(c, attr) for c in pool]) if pool else np.array([])

    def average_wait_time(self, last_n: Optional[int] = None) -> float:
        v = self._values("wait_time", last_n)
        return float(v.mean()) if v.size else 0.0

    def average_service_time(self, last_n: Optional[int] = None) -> float:
        v = self._values("service_time", last_n)
        return float(v.mean()) if v.size else 0.0

    def rolling_average_wait(self) -> float:
        return self.average_wait_time(last_n=self.rolling_window)

    def rolling_average_service(self) -> float:
        return self.average_service_time(last_n=self.rolling_window)

    def percentile(self, attr: str, p: float, last_n: Optional[int] = None) -> float:
        v = self._values(attr, last_n)
        return float(np.percentile(v, p)) if v.size else 0.0

    def summary(self) -> dict:
        wait = self._values("wait_time")
        service = self._values("service_time")
        system = self._values("time_in_system")
        if wait.size == 0:
            return {"count": 0}
        return {
            "count": len(self.customers),
            "avg_wait": float(wait.mean()),
            "median_wait": float(np.median(wait)),
            "p90_wait": float(np.percentile(wait, 90)),
            "max_wait": float(wait.max()),
            "avg_service": float(service.mean()),
            "median_service": float(np.median(service)),
            "p90_service": float(np.percentile(service, 90)),
            "avg_time_in_system": float(system.mean()),
        }

    def print_summary(self):
        s = self.summary()
        if s["count"] == 0:
            print("No completed customers yet.")
            return
        print(f"Customers served: {s['count']}")
        print(f"Avg waiting time:  {s['avg_wait']:.2f}  (median {s['median_wait']:.2f}, "
              f"p90 {s['p90_wait']:.2f}, max {s['max_wait']:.2f})")
        print(f"Avg service time:  {s['avg_service']:.2f}  (median {s['median_service']:.2f}, "
              f"p90 {s['p90_service']:.2f})")
        print(f"Avg time in system: {s['avg_time_in_system']:.2f}")


# ---------------------------------------------------------------------------
# Discrete-event simulation of a multi-counter billing hall (M/M/c style),
# with a time-varying arrival rate to create a busy period.
# ---------------------------------------------------------------------------
def simulate_billing_hall(
    num_counters: int = 3,
    mean_service_time: float = 3.0,   # minutes per transaction, on average
    sim_duration: float = 200.0,      # minutes
    seed: int = 11,
) -> MetricsTracker:
    rng = np.random.default_rng(seed)
    tracker = MetricsTracker(rolling_window=20)

    def arrival_rate(t: float) -> float:
        # customers per minute; ramps up mid-simulation (rush period)
        base = 0.5
        surge = 0.8 if 70 <= t <= 140 else 0.0
        return base + surge

    # counters: next time each counter becomes free
    counter_free_at = [0.0] * num_counters

    t = 0.0
    customer_id = 0
    while t < sim_duration:
        rate = arrival_rate(t)
        interarrival = rng.exponential(1.0 / rate)
        t += interarrival
        if t >= sim_duration:
            break

        # pick the counter that frees up soonest (join-shortest-remaining-work)
        counter_id = int(np.argmin(counter_free_at))
        service_start = max(t, counter_free_at[counter_id])
        service_time = rng.exponential(mean_service_time)
        service_end = service_start + service_time
        counter_free_at[counter_id] = service_end

        customer = Customer(
            id=customer_id,
            arrival_time=t,
            counter_id=counter_id,
            service_start_time=service_start,
            service_end_time=service_end,
        )
        tracker.record(customer)
        customer_id += 1

    return tracker


def run_demo():
    tracker = simulate_billing_hall(num_counters=3, mean_service_time=3.0, sim_duration=200.0)

    print("Overall metrics")
    print("---------------")
    tracker.print_summary()

    # Show how the rolling average wait/service time evolves over the day
    print("\nRolling averages every 20 customers:")
    print(f"{'n':>5} {'time':>8} {'roll_wait':>10} {'roll_service':>13}")
    for i in range(20, len(tracker.customers) + 1, 20):
        sub = MetricsTracker()
        sub.customers = tracker.customers[:i]
        t_now = tracker.customers[i - 1].service_end_time
        roll_wait = tracker.average_wait_time(last_n=20) if i == len(tracker.customers) else \
            float(np.mean([c.wait_time for c in tracker.customers[max(0, i - 20):i]]))
        roll_service = float(np.mean([c.service_time for c in tracker.customers[max(0, i - 20):i]]))
        print(f"{i:>5} {t_now:>8.1f} {roll_wait:>10.2f} {roll_service:>13.2f}")

    # Suggest a measured service rate per counter, usable by the counter
    # recommender from before: service_rate_per_counter = 1 / avg_service_time
    avg_service = tracker.average_service_time()
    if avg_service > 0:
        print(f"\nMeasured service_rate_per_counter (for counter_recommender.py) "
              f"= 1 / {avg_service:.2f} = {1.0 / avg_service:.3f} customers/min/counter")

    try:
        import matplotlib.pyplot as plt

        times = [t for t, w, s in tracker.timeline]
        waits = [w for t, w, s in tracker.timeline]
        services = [s for t, w, s in tracker.timeline]

        def rolling(values, window=15):
            out = []
            for i in range(len(values)):
                lo = max(0, i - window + 1)
                out.append(np.mean(values[lo:i + 1]))
            return out

        roll_wait_series = rolling(waits)
        roll_service_series = rolling(services)

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(times, roll_wait_series, label="Rolling avg wait time", color="crimson")
        ax.plot(times, roll_service_series, label="Rolling avg service time", color="teal")
        ax.axvspan(70, 140, color="orange", alpha=0.15, label="Rush period")
        ax.set_xlabel("Simulation time (minutes)")
        ax.set_ylabel("Minutes")
        ax.set_title("Rolling Average Waiting & Service Time")
        ax.legend()
        fig.tight_layout()
        out_dir = os.environ.get("OUTPUT_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs"))
        os.makedirs(out_dir, exist_ok=True)
        fig.savefig(os.path.join(out_dir, "wait_service_time_demo.png"), dpi=150)
        print("\nSaved plot to wait_service_time_demo.png")
    except ImportError:
        pass


if __name__ == "__main__":
    run_demo()
