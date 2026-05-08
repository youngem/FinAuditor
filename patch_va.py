import re,io


def main():
    p='verification_agent.py'
    s=open(p,'r',encoding='utf-8').read()
    pat=re.compile(r"prompt = f\"\"\".*?\"\"\"", re.S)
    new=(
        'prompt = ('
        '\n                f"You will receive chunk {idx} of {len(windows)} from an investment report.\\n"'
        '+                "Chunk extraction rules:\\n"'
        '+                "- Text was generated with a sliding window (12k chars, 1k overlap)\\n"'
        '+                "- Rewrite pronouns and shorthand so each claim can stand alone\\n"'
        '+                "- Focus on quantitative facts: revenue, EPS, margins, growth, forecasts\\n"'
        '+                f"- Return {(\'at most \' + str(remaining)) if remaining else \'all available\'} complete sentences\\n"'
        '+                "Output format: Python list of rewritten claims.\\n"'
        '+                f"Chunk {idx}/{len(windows)}:\\n{chunk}\\n"'
        '+            )'
    )
    s2=pat.sub(new,s, count=1)
    open(p,'w',encoding='utf-8').write(s2)
    print('done')


if __name__ == "__main__":
    main()
