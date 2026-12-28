# 全双工实时因果门控与分层自演化技能库交互演示（Full-Duplex Demo & `hvg_skill_gate` 插件）

## 一键启动（本地纯 CPU / 零 GPU / 零额外 Web 依赖）

方式 1（命令行）：
```powershell
python -B -X utf8 .\duplex_demo\server.py --port 8765 --open
```

方式 2（Windows 双击）：
直接双击 [run_demo.bat](file:///./duplex_demo/run_demo.bat)，浏览器会自动打开 `http://127.0.0.1:8765`。

## 两大交互演示模块

1. **Tab 1 · 全双工 173/173 实机交互回放实验室**
   - 直接加载 `S07b + S13 + S22` 全部 **173 条真实 `AV-DuplexBench` 流式推理日志**（真打断 81 / 附和 49 / 背景人声 43）；
   - 提供一键答辩高光案例（真打断秒切回答 Q2、附和抗 VAD 误触、背景人声抗干扰）；
   - 实时动画绘制每 160 ms 逐帧 `Joint Gate (4 KB)` vs `Acoustic` vs `Energy/VAD` 门控波形，并排对比 `Natural / VAD / Joint / Shared` 四种策略的实时截断时刻与二轮回复文本，可选开启浏览器语音合成（Web Speech TTS）现场听觉演示打断效果。
2. **Tab 2 · 在线自演化技能库实时沙盒（`G2_hier_safe_clipped`）**
   - 后端真实运行独立封装的 [hvg_skill_gate.py](file:///./duplex_demo/hvg_skill_gate.py)（零额外特征字节单拷贝共享存储 + Representer 子空间近端残差整合 + 有界 Split-Conformal `+1` 校准 + 严格因果 65/35 影子 FPR 非退化门控）；
   - 支持自由切换 4 个真实全双工语音流（`AV_early` / `SW_clean` / `SW_history` / `ZH_clean`）、一键跑完 Day-1 → Day-2 跨场景流，或逐条点击人工反馈（真打断 / 无需打断），实时观看新技能槽诞生、毫秒级整合、晋升/回退状态与准确率曲线。

## 在任意 PyTorch / Hugging Face 模型中复用 `hvg_skill_gate`

```python
from hvg_skill_gate import GateConfig, HierarchicalSkillGate

gate = HierarchicalSkillGate(dim=4096, config=GateConfig(target_fpr=0.10, guard_fpr=0.12))
dec = gate.predict(hidden_state_tensor, z0=static_head_logit)
# ... 部署期收到真实反馈 y in {0, 1} 后 ...
events = gate.observe_feedback(hidden_state_tensor, z0=static_head_logit, y=y, slot_id=dec.slot_id)
```
