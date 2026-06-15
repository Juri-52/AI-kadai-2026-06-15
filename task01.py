import pandas as pd
import matplotlib.pyplot as plt
import japanize_matplotlib
from sklearn.linear_model import LinearRegression

# =========================================
# task01: CSVを読んで、はじめての予測
# =========================================
# 勉強時間からテストの点数を予測します。

# TODO 1: study_scores_dirty.csv を読み込んでください
# 変数名は df にしてください
df = pd.read_csv("study_scores_dirty.csv")

# TODO 2: 重複している行を削除してください
df = df.drop_duplicates(keep="last")

# TODO 3: hours の「時間」を削除して、数値に変換してください
df["hours"] = df["hours"].astype(str).str.replace("時間","",regex=False)
df["hours"] = pd.to_numeric(df["hours"],errors="coerce")

# TODO 4: score を数値に変換してください
df["score"] = pd.to_numeric(df["score"],errors="coerce")

# TODO 5: 欠損値がある行を削除してください
# きれいにしたデータは df_clean という変数に入れてください
df = df.dropna()
df_clean = df

# TODO 6: 説明変数 X と目的変数 y を作ってください
# X は df_clean[["hours"]]、y は df_clean["score"] にしてください
x = df_clean[["hours"]]
y = df_clean["score"]

# TODO 7: LinearRegression のモデルを作ってください
# 変数名は model にしてください
model = LinearRegression()

# TODO 8: model を学習してください
model.fit(x,y)

# TODO 9: 6時間勉強したときの点数を予測してください
# 結果は predicted_score という変数に入れてください
# ヒント:
# predict() の結果はリストのような形になります。
# predicted_score = model.predict([[6]])
predicted_score = model.predict([[6]])

# TODO 10: きれいにしたデータを散布図で表示してください
plt.scatter(x, y)
plt.grid(True)

# TODO 11: 6時間の予測点も同じグラフに表示してください
# ヒント:
# plt.scatter([6], predicted_score)
plt.scatter([6],predicted_score)

# TODO 12: グラフのタイトル、x軸ラベル、y軸ラベルを設定してください
plt.title("勉強時間とテスト成績の相関")
plt.xlabel("勉強時間")
plt.ylabel("点数")

# TODO 13: predicted_score を表示してください
print(predicted_score)

# TODO 14: グラフを表示してください
plt.show()