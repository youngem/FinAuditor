# 快速开始指南

## 1. 配置 API 密钥

编辑 `config.py` 文件，设置你的 API 密钥：

```python
class APIConfig:
    SILICONFLOW_API_KEY = "你的硅集流动API密钥"
    SILICONFLOW_BASE_URL = "https://api.siliconflow.cn/v1"
    MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"

    SERPER_API_KEY = "你的Serper密钥"
    SERPER_URL = "https://google.serper.dev/search"
```

或者使用环境变量：
```bash
export SILICONFLOW_API_KEY="你的密钥"
export SERPER_API_KEY="你的密钥"
```

## 2. 安装依赖

```bash
pip install -r requirements.txt
```

第一次运行时会自动下载 sentence-transformer 模型（约 90MB）。

## 3. 测试系统

```bash
python test_system.py
```

这会测试所有组件是否正常工作。

## 4. 运行系统

### 测试模式（处理 2 条数据）
```bash
python main.py --test
```

### 处理指定数量
```bash
python main.py --max-items 10
```

### 全量处理
```bash
python main.py
```

## 输出结果

结果保存在 `results/` 文件夹中：
- `{doc_id}_code_interpreter.xml` - 使用工具的验证结果
- `{doc_id}_pure_llm.xml` - 不使用工具的验证结果（对照组）

## 数据结构说明

### publicData.csv 列：
- `doc_id`: 文档ID
- `generated_report`: 研报内容（HTML格式）
- `company_name`: 公司标识（如 MDT_q2_2022）
- `financial_decision_day/week/month`: 投资决策（-1/0/1）
- `day_label/week_label/month_label`: 实际股价走势（1/-1）
- `Clarity/Logic/Persuasiveness/Readability/Usefulness`: 质量评分

### ECTsum/ 文件夹：
- 每个子文件夹对应一个公司财报
- `source.txt`: 完整的电话会议纪要
- `ref.md`: 参考摘要

### stock_data_akshare/ 文件夹：
- CSV 文件格式：`{TICKER}_2016_2022.csv`
- 列：date, open, high, low, close, volume

## 系统流程

1. **加载数据** - 读取 publicData.csv，匹配 transcript 和股价数据
2. **提取断言** - 从研报中提取 5-10 个关键断言
3. **验证断言** - 使用 ReAct 循环验证每个断言
   - 语义搜索：在会议纪要中查找证据
   - 代码执行：计算增长率、波动率等指标
4. **生成 XML** - 保存完整的推理轨迹

## 消融实验说明

系统会对每个研报生成两个版本：
- **实验组**（use_tools=True）：Agent 可以使用工具
- **对照组**（use_tools=False）：Agent 只能用纯推理

这样可以对比工具使用对验证准确性的影响。

## 常见问题

### Q: 导入错误 "No module named '1_data_loader'"
A: main.py 已经使用 importlib 动态导入，应该不会有这个问题。

### Q: API 调用失败
A: 检查 config.py 中的 API_KEY 是否正确设置。

### Q: 找不到数据文件
A: 确保 publicData.csv、ECTsum/、stock_data_akshare/ 都在项目根目录。

### Q: sentence-transformers 下载慢
A: 第一次运行会下载模型，可能需要几分钟。可以设置代理或手动下载模型文件。

## 性能优化建议

1. **使用 GPU**：sentence-transformers 支持 GPU 加速
2. **分批处理**：用 `--max-items` 参数分批处理大数据集
3. **缓存向量**：可以修改代码保存 embeddings 避免重复计算

## 下一步

处理完数据后：
1. 分析 XML 文件中的推理轨迹
2. 统计 SUPPORTED/REFUTED/INCONCLUSIVE 的比例
3. 比较实验组和对照组的准确率
4. 使用 XML 数据训练 reward model
