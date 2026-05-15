# Planning & Control Lab

## 1. One-line Summary
Autonomous driving planning and control algorithms — A*, Frenet planner, Hybrid A*, Pure Pursuit, Stanley, MPC — with scenario-based benchmarking.

## 2. What This Proves
- Global path planning with A* and Dijkstra
- Local trajectory planning using Frenet frame sampling
- Hybrid A* with Reeds-Shepp curves for parking
- Lateral control: Pure Pursuit, Stanley controller
- Longitudinal control: PID speed controller
- Model Predictive Control (MPC) implementation
- Scenario-based testing and metric comparison

## 3. Tech Stack
- Python 3.10+ (planning algorithms, MPC)
- C++17 (Hybrid A*, ROS2 nodes)
- ROS2 Humble
- numpy, scipy, matplotlib
- CasADi (MPC solver)

## 4. Algorithm Coverage

| Category | Algorithm | Language | Status |
|----------|-----------|----------|--------|
| Global planning | A* | Python | Done |
| Global planning | Dijkstra | Python | Done |
| Local planning | Frenet sampler | Python | Done |
| Local planning | Hybrid A* | C++ | Done |
| Lateral control | Pure Pursuit | C++ | Done |
| Lateral control | Stanley | C++ | Done |
| Long. control | PID | C++ | Done |
| Optimal control | MPC | Python | Done |

## 5. How to Run

```bash
# Python planning demo
python3 scripts/run_scenario.py --scenario scenarios/lane_change.yaml

# Benchmark all planners
python3 scripts/benchmark_planners.py

# Plot tracking error
python3 scripts/plot_tracking_error.py --bag data/run.db3

# ROS2 integration
ros2 launch planning_control.launch.py scenario:=lane_change
```

## 6. Experiments

### Planning Metrics

| Scenario       | Planner   | Latency | Path Length | Collision |
|----------------|-----------|---------|-------------|-----------|
| Straight road  | A*        | 3 ms    | 50.2 m      | 0%        |
| Lane change    | Frenet    | 8 ms    | 52.1 m      | 0%        |
| Parking        | Hybrid A* | 45 ms   | 18.3 m      | 0%        |
| Dynamic obs.   | Frenet    | 12 ms   | 55.4 m      | 0%        |

### Control Metrics (Lane Follow)

| Controller   | Lateral RMSE | Heading RMSE | Max Jerk   |
|--------------|--------------|--------------|------------|
| Pure Pursuit | 0.18 m       | 2.1°         | 1.2 m/s³   |
| Stanley      | 0.12 m       | 1.4°         | 0.9 m/s³   |
| MPC          | 0.08 m       | 0.8°         | 0.6 m/s³   |

## 7. Failure Cases
- Frenet planner fails with dense dynamic obstacle field
- Hybrid A* slow (>100ms) for large parking lots without heuristic tuning
- MPC instability with wrong vehicle model parameters

## 8. Limitations
- No interaction-aware planning (assumes other agents are static)
- MPC horizon limited to 2s due to computation budget
