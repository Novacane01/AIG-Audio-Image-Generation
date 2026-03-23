import pandas as pd
import json

df_full = None

for i in range(1,4):
    df = pd.read_csv(f"submissions_v{i}.csv", index_col=0)
    with open("answers.json") as f:
        data = json.load(f)[0]
        questions = data[f"question_order_v{i}"]
        for idx, row in zip(df.index, df.values):
            responses = row[2:]

            score = sum(1 if data["response_key"][q] == r else 0 for q,r in zip(questions, responses)) / len(questions)
            df.loc[idx, "score"] = score

    df_full = pd.concat([df_full, df])
print(df_full["score"].describe())
