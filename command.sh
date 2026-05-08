
# 清除有问题的消融结果, 但保留 fincritic_full 的结果
rm -rf re/results/ablation_no_tools/
rm -rf re/results/ablation_code_only/
rm -rf re/results/ablation_no_code/
rm -rf re/results/ablation_search_only/
rm -rf re/results/ablation_zeroshot/
rm -rf re/results/baseline_direct_scoring/



# 测试完整系统 (应该和之前行为一致)
python main.py --test --experiment fincritic_full --no-resume

# 测试消融: 只有 code
python main.py --test --experiment ablation_code_only --no-resume

# 测试消融: 没有 code
python main.py --test --experiment ablation_no_code --no-resume

# 测试消融: 无工具
python main.py --test --experiment ablation_no_tools --no-resume

# 测试消融: 只有 search
python main.py --test --experiment ablation_search_only --no-resume

# 测试消融: zero-shot
python main.py --test --experiment ablation_zeroshot --no-resume

# 测试: LLM 直接打分基线
python main.py --test --experiment baseline_direct_scoring --no-resume


# 2. 正式运行消融实验 (全量数据)


# 方案A: 逐个运行 (推荐, 方便观察日志)
python main.py --experiment ablation_no_tools --skip-rubrics --worker-id 0
python main.py --experiment ablation_code_only --skip-rubrics --worker-id 1
python main.py --experiment ablation_no_code --skip-rubrics --worker-id 2
python main.py --experiment ablation_search_only --skip-rubrics --worker-id 3
python main.py --experiment ablation_zeroshot --skip-rubrics --worker-id 0

# 方案B: 后台并行 (快, 但注意 API 限流)
nohup python main.py --experiment ablation_no_tools --skip-rubrics --worker-id 0 > log_no_tools.txt 2>&1 &
nohup python main.py --experiment ablation_code_only --skip-rubrics --worker-id 1 > log_code_only.txt 2>&1 &
nohup python main.py --experiment ablation_no_code --skip-rubrics --worker-id 2 > log_no_code.txt 2>&1 &
nohup python main.py --experiment ablation_search_only --skip-rubrics --worker-id 3 > log_search_only.txt 2>&1 &

# zero-shot 很快 (每条只调一次 API), 可以最后单独跑
python main.py --experiment ablation_zeroshot --skip-rubrics --worker-id 0

# 3. 运行 LLM 直接打分基线


python main.py --experiment baseline_direct_scoring --skip-rubrics --worker-id 0


# 4. 运行 rubrics 评估 (只在 full system 上跑)

python main.py --experiment fincritic_full_rubrics --worker-id 0

# 5. 评估 (汇总所有结果)


python evaluate_metrics.py

# 单独运行 rubrics agreement 分析
python rubrics_agreement.py --experiment fincritic_full_rubrics


# 6. 限制数据量运行 (调试或时间紧张时)

# 只跑前 10 条
python main.py --max-items 10 --experiment ablation_code_only --skip-rubrics --no-resume

# 从第 20 条开始跑 10 条
python main.py --max-items 10 --start 20 --experiment ablation_code_only --skip-rubrics