import pandas as pd
import os, re


def main():
    # 统计 verdict 分布
    results_dir = "results/fincritic_full"
    verdicts = {"SUPPORTED": 0, "REFUTED": 0, "INCONCLUSIVE": 0}

    for fname in os.listdir(results_dir):
        if not fname.endswith(".xml"):
            continue
        with open(os.path.join(results_dir, fname), "r", encoding="utf-8") as f:
            content = f.read()
        for m in re.finditer(r"<FinalVerdict>(.*?)</FinalVerdict>", content):
            v = m.group(1).strip().upper()
            if v in verdicts:
                verdicts[v] += 1

    print("=== Verdict 分布 ===")
    total = sum(verdicts.values())
    for k, v in verdicts.items():
        print(f"  {k}: {v} ({v/total*100:.1f}%)")

    # Always-SUPPORTED baseline
    df = pd.read_csv("publicData.csv")
    # 如果永远信任报告（不做验证），accuracy 是多少？
    # 需要知道报告的推荐和人类决策的一致率
    print(f"\n=== 人类决策中 BUY 比例 ===")
    for col in ['financial_decision_day','financial_decision_week','financial_decision_month']:
        buy_rate = (df[col] == 1).mean()
        print(f"  {col}: {buy_rate:.3f}")


if __name__ == "__main__":
    main()
