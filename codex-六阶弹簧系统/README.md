# 六阶弹簧–质量系统：Traj-CBF 与 HOCBF 数值实验

本目录是独立的 Python 数值实验。它比较三级串联弹簧–质量系统上的 Traj-CBF 与 HOCBF，目标是让第三个质量块从安全集内侧靠近边界 \(z_3=1.5\)，并以完整停止集合而不是“第一次到边界”定义收敛时间。

## 方法边界

- 主公平对比：`traj_cbf_horizon` 与 `hocbf_horizon` 共用同一个 11 次输出多项式、代价、输入边界、预测时域、配置点、初始匹配、控制周期和 RK4；唯一变化是安全不等式。
- 工程基线：`hocbf_qp` 是逐周期点式 HOCBF-QP，仅用于说明传统在线安全滤波行为，不作为“只改变安全约束”的主结论。
- 所有曲线和 \(T_{stop}\) 均由实际连续 ODE 的 RK4 执行日志得到。
- 不包含 TTCBF/aTTCBF、ReCBF、多障碍物、参数敏感性、Monte Carlo、ROS/Gazebo 或真实硬件。

## 运行

```bash
cd /home/zw/TrajCBF/TCBF数值仿真实验/codex-六阶弹簧系统
python3 -m pytest -q tests
PYTHONPATH=src python3 scripts/run_boundary_comparison.py \
  --config configs/main_boundary_goal.yaml \
  --output-dir results/main_boundary_goal
```

结果包括：

- `summary.json`：每种方法的安全性、停止时间、求解统计和失败原因；
- `logs/*.npz`：真实 ODE 时间序列；
- `figures/h_convergence.{pdf,png}`：唯一主图；
- `figures/stop_conditions.{pdf,png}`、`figures/control_input.{pdf,png}`：辅助验证图。

参数在 `configs/main_boundary_goal.yaml` 固定。执行前请先阅读 [阅读理解与执行计划.md](阅读理解与执行计划.md)。

## TTCBF 论文内部目标复现实验

该实验与原边界目标实验隔离，采用论文参考代码中的内部目标：
\(z_{3,\rm des}=1.0\)、安全边界 \(z_{3,\rm safe}=1.5\)。因此安全函数应收敛到
\(h=0.5\)，而非零。正式图只显示 Traj-CBF 与一个自动选择的点式 HOCBF 基线：
若任一硬 HOCBF-QP gain 全程安全且完成，则显示该硬方法；否则显示明确标注的
`HOCBF-QP-SLACK`，并额外导出 slack 图。失败硬方法只记录在诊断 JSON，绝不画成
一段看似有效的对比曲线。

```bash
cd /home/zw/TrajCBF/TCBF数值仿真实验/codex-六阶弹簧系统
PYTHONPATH=src python3 scripts/run_paper_scenario_comparison.py \
  --config configs/paper_internal_goal.yaml \
  --output-dir results/paper_scenario_traj_vs_hocbf
```

详细的隔离原则、方法选择规则、修改清单和本次真实 RK4 结果见
[TTCBF论文场景调整与修改记录.md](TTCBF论文场景调整与修改记录.md)。
