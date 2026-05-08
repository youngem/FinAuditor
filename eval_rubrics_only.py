"""
eval_rubrics_only.py
评估 rubrics-only 结果和人工评分的相关性

用法:
  python eval_rubrics_only.py
  python eval_rubrics_only.py --results-dir results/rubrics_only
"""
import glob, re, os, argparse
import numpy as np
from scipy import stats
from config import SystemConfig

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=str,
                        default=os.path.join(SystemConfig.RESULTS_PATH, "rubrics_only"))
    args = parser.parse_args()

    dims = ["Clarity", "Logic", "Persuasiveness", "Readability", "Usefulness"]
    system_scores = {d: [] for d in dims}
    human_scores = {d: [] for d in dims}

    xml_files = glob.glob(os.path.join(args.results_dir, "*.xml"))

    for fpath in xml_files:
        content = open(fpath, 'r', encoding='utf-8').read()
        qs_match = re.search(r'<QualityScores>(.*?)</QualityScores>', content, re.DOTALL)
        if not qs_match:
            continue
        qs_block = qs_match.group(1)

        for dim in dims:
            sys_m = re.search(rf'<Dimension name="{dim}" score="(\d+)">', content)
            hum_m = re.search(rf'<{dim}>([\d.]+)</{dim}>', qs_block)
            if not sys_m or not hum_m:
                continue
            sys_score = int(sys_m.group(1))
            hum_score = float(hum_m.group(1))
            if hum_score <= 0:
                continue
            system_scores[dim].append(sys_score)
            human_scores[dim].append(hum_score)

    print(f"Files found: {len(xml_files)}")
    print()
    print(f"{'Dimension':<18} {'N':>4} {'Pearson':>8} {'Spearman':>8} {'Sys_avg':>8} {'Hum_avg':>8}")
    print("-" * 65)

    all_pr, all_sr = [], []
    for dim in dims:
        n = len(system_scores[dim])
        if n < 3:
            print(f"{dim:<18} {n:>4}      N/A      N/A")
            continue
        pr, _ = stats.pearsonr(system_scores[dim], human_scores[dim])
        sr, _ = stats.spearmanr(system_scores[dim], human_scores[dim])
        sys_avg = np.mean(system_scores[dim])
        h_avg = np.mean(human_scores[dim])
        print(f"{dim:<18} {n:>4} {pr:>8.3f} {sr:>8.3f} {sys_avg:>8.1f} {h_avg:>8.1f}")
        all_pr.append(pr)
        all_sr.append(sr)

    if all_pr:
        print("-" * 65)
        print(f"{'Average':<18} {'':>4} {np.mean(all_pr):>8.3f} {np.mean(all_sr):>8.3f}")

if __name__ == "__main__":
    main()