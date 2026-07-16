# TTCBF 论文场景调整与修改记录

## 目的与范围

本次新增的是一个独立的六阶弹簧质量数值实验，用于在 TTCBF 参考代码相同的
内部目标场景中，观察 Traj-CBF 与标准点式 HOCBF-QP 的真实闭环行为。它不替代、
不覆盖原有 `main_boundary_goal.yaml` 与 `results/main_boundary_goal/` 的边界目标实验。

本次不实现或绘制以下内容：TTCBF/aTTCBF 控制器、橙色 `Horizon-HOCBF` 曲线、失败
HOCBF-QP 的短前缀、预测轨迹冒充实际轨迹，或未标明 slack 的 HOCBF 曲线。

## 场景与物理含义

参考代码的平衡点偏移坐标采用：

\[
z(0)=[0,0,0,2,1,0]^\top,
\quad z_{3,\mathrm{des}}=1.0,
\quad z_{3,\mathrm{safe}}=1.5.
\]

它对应物理位置的第三质量块目标 \(x_{3,\mathrm{des}}=3.0\,\mathrm m\)，安全上界
\(x_{3,\mathrm{safe}}=3.5\,\mathrm m\)。安全函数为：

\[
h(t)=1.5-z_3(t)\ge0.
\]

目标位于安全边界内侧，因此稳态安全裕度不是零而是：

\[
h_\mathrm{target}=1.5-1.0=0.5\,\mathrm m.
\]

故本场景用 \(|z_3-1.0|\) 判断到达目标；不使用 \(h\to0\) 作为收敛判据。

## 新增文件与最小修改

| 路径 | 作用 |
|---|---|
| `configs/paper_internal_goal.yaml` | 独立场景、硬 HOCBF gain 顺序与 slack 参数。 |
| `scripts/run_paper_scenario_comparison.py` | 运行真实 RK4 比较，自动选择可画的 HOCBF 基线。 |
| `src/spring_mass_traj_cbf/paper_plotting.py` | 只绘制正式选择的两种方法。 |
| `tests/test_paper_internal_goal.py` | 检查内部目标安全裕度和 slack QP 输入边界。 |
| `results/paper_scenario_traj_vs_hocbf/` | 本次独立原始日志、图和 JSON 结果。 |

为支持内部目标和显式 slack，`execution.py`、`metrics.py`、`planners.py` 仅增加了
`desired_z3` 的回退逻辑与 `PlanResult.slack` 的记录。旧配置没有 `desired_z3` 时仍回退
到原来的 `safe_z3`，因此原边界实验行为保持不变。

## 方法选择规则

每个控制周期均由同一 1 ms RK4 ODE 推进；图中的状态和输入都来自执行日志。

硬 HOCBF-QP 依次尝试预定义的等增益：

\[
k_i\in\{1,1.5,2,2.5,3,3.5,4,4.5,5\},\quad i=1,\ldots,6.
\]

硬方法只有同时满足“QP 全程有解、\(h\ge0\)、并达到完整停止条件”时，才有资格进入
正式图。否则不画其失败前缀。若所有硬 gain 均不合格，才运行：

\[
\min_{u,\delta\ge0}(u-u_{\rm nom})^2+10^8\delta^2,
\quad \psi_6(x,u)+\delta\ge0,
\quad -5\le u\le5.
\]

这时图例必须写为 `HOCBF-QP-SLACK`，并输出 `hocbf_slack.png`。Slack 不等于安全保证；
仍必须以实际 \(h(t)\) 判断是否发生安全越界。

## 本次运行命令

```bash
cd /home/zw/TrajCBF/TCBF数值仿真实验/codex-六阶弹簧系统
PYTHONPATH=src pytest -q
PYTHONPATH=src python3 scripts/run_paper_scenario_comparison.py \
  --config configs/paper_internal_goal.yaml \
  --output-dir results/paper_scenario_traj_vs_hocbf
```

## 2026-07-16 真实 RK4 结果

执行配置：控制周期 0.01 s、ODE 步长 0.001 s、时长 15 s、输入边界
\([-5,5]\) N、Traj-CBF \(\gamma=2\)。

| 方法 | 选择结果 | 最小 \(h\) | 最大 \(|u|\) | 完整停止时间 |
|---|---:|---:|---:|---:|
| Traj-CBF | 正式图 | 0.257887 m | 4.756635 N | 7.308 s |
| 硬 HOCBF-QP, gain=1.0 | 不进入正式图 | -0.170637 m | 5.0 N | 无 |
| 硬 HOCBF-QP, gain=1.5 | 不进入正式图 | -0.506490 m | 5.0 N | 7.811 s，但不安全 |
| HOCBF-QP-SLACK, gain=1.0 | 正式图回退方法 | -0.170637 m | 5.0 N | 无 |

其余硬 gain（2.0 至 5.0）在闭环早期遇到 `HOCBF_INPUT_CONFLICT`，即 HOCBF 半空间
与 \([-5,5]\) N 输入边界没有交集。

结论必须如实表述：在该参考初态和本次标准点式 HOCBF-QP 建模下，Traj-CBF 完成了
全程安全的内部目标跟踪；所尝试的硬 HOCBF 不具备全程安全完成性，slack 版本也发生
\(h<0\)，所以它仅是“可执行的软约束基线”，不能被称为安全成功。该结果不是通过截断
曲线、隐藏 slack 或放宽输入上限获得的。

## 结果文件说明

```text
results/paper_scenario_traj_vs_hocbf/
├── logs/                     # 真实 RK4 样本，包含 time/state/control/h/slack
├── figures/safety_h.png      # 安全函数、h=0 与 h_target=0.5
├── figures/target_error.png  # 内部目标误差
├── figures/control_input.png # 实际输入与 ±5 N 边界
├── figures/stop_conditions.png
├── figures/hocbf_slack.png   # 只在 Slack 回退时存在
├── hard_hocbf_diagnostic.json
└── summary.json
```

`hard_hocbf_diagnostic.json` 保存每一个硬 gain 的失败原因；它是诊断证据，不是正式
绘图数据。若后续改变初态、输入边界或 HOCBF 结构，必须新建配置和结果目录，不能覆盖
本次结果。
