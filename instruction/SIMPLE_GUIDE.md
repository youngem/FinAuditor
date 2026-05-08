# FinCritic 使用流程 - 简明版

## 你现在只需要关注这些文件

### 核心系统（5个文件）
1. **config.py** - 配置API密钥和参数
2. **data_loader.py** - 加载数据
3. **stock_analyzer.py** - 分析股价
4. **semantic_search.py** - 语义搜索
5. **verification_agent.py** - 验证报告
6. **main.py** - 运行系统

### 评估工具（1个文件）
7. **evaluate.py** - 查看系统优势（对比有/无工具）

---

## 完整使用流程

### 第1步：运行系统生成验证结果

```bash
# 测试2个报告
python main.py --test

# 或处理更多
python main.py --max-items 10
```

**输出**：`results/` 文件夹中的 XML 文件
- `{doc_id}_code_interpreter.xml` - 有工具的验证
- `{doc_id}_pure_llm.xml` - 无工具的验证（对照组）

### 第2步：分析结果看优势

```bash
python evaluate.py
```

**输出**：消融实验对比
- Code Interpreter（有工具）的准确率
- Pure LLM（无工具）的准确率
- 系统改进百分比

---

## 就这么简单

1. **运行** `python main.py --test`
2. **分析** `python evaluate.py`
3. **查看** `results/` 里的 XML 文件

---

## 当前设置

### 验证模式：按段落验证
- Financial Analysis（财务）
- Market Analysis（市场）
- Sentiment Analysis（情绪）
- Valuation Analysis（估值）
- Risk Analysis（风险）
- Recommendation（建议）

每个段落独立验证，覆盖完整报告。

### 可调参数（在 config.py）
```python
TEMPERATURE = 0.5              # LLM温度
MAX_REASONING_STEPS = 5        # ReAct最大步数
```

---

## 常见问题

**Q: 报告太长怎么办？**
A: 系统会按段落分批验证，不会截断。

**Q: API调用太多？**
A: 已优化为按段落（6-12次/报告），比之前的逐claim方式少50%。

**Q: 怎么看系统优势？**
A: 运行 `python evaluate.py` 查看消融实验对比。

**Q: 旧代码在哪？**
A: `oldbackup/` 文件夹，完全没动。

---

## 文件用途一览表

| 文件 | 用途 | 需要改吗 |
|------|------|---------|
| config.py | 设置API密钥 | ✓ 需要 |
| main.py | 运行验证 | ✗ 不用 |
| evaluate.py | 查看优势 | ✗ 不用 |
| data_loader.py | 加载数据 | ✗ 不用 |
| verification_agent.py | 验证逻辑 | ✗ 不用 |
| oldbackup/* | 旧代码备份 | ✗ 不用 |

---

## 总结

**你只需要做2件事：**
1. `python main.py --test` → 生成验证结果
2. `python evaluate.py` → 看系统优势

就这么简单！
