# MPVDHS —— Multi-Path Parallel Vector-Divergence Hallucination Suppression（多路径并行向量分歧检测幻觉抑制）

基于 HuggingFace transformers 实现的大语言模型推理系统：每次生成被切成若干**步骤**，每个步骤从当前 KV 缓存并行分叉出 n 条采样路径，逐 token 监测注意力 / 置信度 / 隐藏状态，步骤末尾用 FastDTW 对齐后的向量的头尾相似度判定"创造性分歧 / 错误性分歧 / 无分歧"，根据路径置信度选取的最优路径的 KV 缓存会进入下一步骤。

本项目由AI辅助。

## 安装与运行

```bash
pip install -r requirements.txt

python smoke_test.py          # 冒烟测试
python diagnose_attention.py  # 实测当前模型的注意力相似度分布，校准 ATTN_SIM_THRESHOLD
python main.py                # 进入交互式多轮对话
```

## 工作流程

1. **加载模型**：按 `config.py` 的 `MODEL_PATH` 加载；注意力实现强制 `eager`（SDPA/FlashAttention 拿不到逐 token 注意力权重）。
2. **自动选择设备**：`DEVICE_MODE="auto"` 时有 CUDA 用 GPU，否则 CPU。
3. **参数读取**：所有参数在 `config.py`，按功能分块。
4. **多路径并行**：每个步骤把当前 KV 缓存复制 n 份组成一个 batch，n 条路径**相同采样参数**、各自独立采样；第一步用对话模板`apply_chat_template(add_generation_prompt=True)` 预填充，后续步骤直接复用胜者缓存。
5. **注意力监测**：每生成一个 token，取最后一层注意力、按注意力头平均得到向量，与上一个 token 的向量计算**公共历史部分**（双方都去掉自己所在位置）的余弦相似度；低于 `ATTN_SIM_THRESHOLD` 或采样到 EOS → 到达"该步骤末尾"，暂停该路径并保存其KV 缓存，标记"步骤完成"或"EOS"。注意力向量只滑动保留最近一个（等价于"用过两次即删"）。
6. **置信度监测**：每个 token 的置信度 = 采样时模型原始分布（不乘温度）的 top-1 概率；低于 `CONFIDENCE_THRESHOLD` → 该路径"提前终止"。正常到达步骤末尾的路径，取本步骤所有 token 置信度的**几何平均**作为路径置信度。
7. **隐藏状态序列**：每个 token 的最后一层隐藏向量逐 token 追加；提前终止的路径整条删除。
8. **分歧裁决**：所有路径结束后，未提前终止者按几何平均置信度排序取前二，两条隐藏状态序列 FastDTW 对齐 → 对齐路径前 `HEAD_SPLIT_RATIO`（默认30%）为头部：
   - 头部相似度 < `HEAD_SIM_THRESHOLD` → **创造性分歧**：保留胜者缓存，进入下一步骤；
   - 头部达标但尾部 < `TAIL_SIM_THRESHOLD` → **错误性分歧**：保留胜者缓存并拼接
     `<self-check>`，进入下一步骤；
   - 头尾都达标 → **无分歧**：同创造性分歧处理。
   每步结束后清除所有路径的注意力记录、置信度序列、隐藏状态序列与标记。
9. **特殊情况**：全部路径提前终止或仅剩 1 条时，保留几何平均置信度最高路径的 KV 缓存 + 拼接 `<self-check>`，进入下一步骤。

整段回复在"胜者以 EOS 结束且未拼接 `<self-check>`"时结束；
最终文本 = 每个步骤胜者新增 token 依次拼接。

## 编程接口

```python
from mpvdhs import MPVDHSEngine

engine = MPVDHSEngine()
messages = [{"role": "user", "content": "你好"}]
result = engine.generate(messages)   # messages 遵循标准对话格式，自动套模板
print(result.text)                   # 最终回复
print(result.stop_reason)            # eos / max_steps / max_total_tokens
print(result.steps)                  # 每个步骤的诊断信息
```

## 实现注意事项

- **开销**：每步骤同时持有 n 条路径的 KV 缓存（批量前向），会导致开销偏大。
- **transformers 兼容**：KV 缓存操作同时兼容旧版（`key_cache/value_cache`）与新版 4.56+（`layers[i].keys/values`）结构。
- **标识符拼接**：模型原本不认识`<self-check>`标记。默认按普通文本分词拼接，仅作为上下文信号；若想让模型真正学会响应它，需自行微调，并把 `SELF_CHECK_AS_SPECIAL` 改为 `True`。
- **其他用法**：可仅作为幻觉监测，且信号可用于模型训练，详见样例 https://www.modelscope.cn/models/GMUnitX/DeepSeek-R1-Distill-Qwen-1.5B-MPVDHS 。

如本项目对你的工作有帮助，欢迎引用。个人介绍请查阅 https://gmunitx.com 。
