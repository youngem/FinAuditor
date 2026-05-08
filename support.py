import os, re
from collections import defaultdict


def main():
    TEAM_ID_MAP = {
        0: "DKE", 1: "DataLovers", 2: "Finturbo", 3: "Jetsons",
        4: "KrazyNLP", 5: "LangKG", 6: "PassionAI", 7: "Bgreens",
        8: "SI4Fin", 9: "SigJBS", 10: "bds-LAB", 11: "iiserb",
    }

    results_dir = "results/fincritic_full"
    team_verdicts = defaultdict(lambda: {"SUPPORTED": 0, "REFUTED": 0, "INCONCLUSIVE": 0, "total": 0})

    for fname in os.listdir(results_dir):
        if not fname.endswith(".xml"):
            continue
        with open(os.path.join(results_dir, fname), "r", encoding="utf-8") as f:
            content = f.read()

        # 提取 team_id
        m = re.search(r"<ReportID>(\d+)_(\d+)</ReportID>", content)
        if not m:
            continue
        tid = int(m.group(1))

        for vm in re.finditer(r"<FinalVerdict>(.*?)</FinalVerdict>", content):
            v = vm.group(1).strip().upper()
            if v in team_verdicts[tid]:
                team_verdicts[tid][v] += 1
                team_verdicts[tid]["total"] += 1

    print(f"{'Team':<12} | {'SUPPORTED':>10} | {'REFUTED':>10} | {'INCONCL':>10} | {'SUP Rate':>10}")
    print("-" * 65)

    # 按 SUPPORTED 率排序
    sorted_teams = sorted(team_verdicts.keys(),
                          key=lambda t: team_verdicts[t]["SUPPORTED"] / max(team_verdicts[t]["total"], 1),
                          reverse=True)

    for rank, tid in enumerate(sorted_teams, 1):
        name = TEAM_ID_MAP.get(tid, f"Team_{tid}")
        s = team_verdicts[tid]
        sup_rate = s["SUPPORTED"] / max(s["total"], 1)
        print(
            f"#{rank:<2} {name:<9} | {s['SUPPORTED']:>10} | {s['REFUTED']:>10} | {s['INCONCLUSIVE']:>10} | {sup_rate:>9.1%}")


if __name__ == "__main__":
    main()
