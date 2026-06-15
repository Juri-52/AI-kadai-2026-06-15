import pandas as pd
import matplotlib.pyplot as plt
import japanize_matplotlib
import setuptools

from sklearn.linear_model import LinearRegression

# =========================================
# task04: CSVのデータと回帰直線をグラフにしよう
# =========================================
# 勉強時間と点数の関係を散布図で表示し、
# 学習した直線も同じグラフに表示します。

# TODO 1: study_scores_dirty.csv を読み込んでください
# 変数名は df にしてください
df = pd.read_csv("study_scores_dirty.csv")

# TODO 2: task01 と同じようにデータをきれいにしてください
# きれいにしたデータは df_clean という変数に入れてください
df = df.drop_duplicates(keep="last")
df["hours"] = df["hours"].astype(str).str.replace("時間","",regex=False)
df["hours"] = pd.to_numeric(df["hours"],errors="coerce")
df["score"] = pd.to_numeric(df["score"],errors="coerce")
df = df.dropna()
df_clean = df

# TODO 3: 説明変数 X と目的変数 y を作ってください
x = df_clean[["hours"]]
y = df_clean["score"]

# TODO 4: LinearRegression のモデルを作ってください
# 変数名は model にしてください。model を学習してください
model = LinearRegression()
model.fit(x,y)

# TODO 5: きれいにしたデータを散布図で表示してください
# - X に対する予測値を predicted_y という変数に入れてください
predicted_y = model.predict(x)
plt.scatter(x,y)

# TODO 7: 回帰直線を折れ線グラフで表示してください
plt.plot(x, predicted_y)

# TODO 8: グラフのタイトル、x軸ラベル、y軸ラベルを設定してください。グラフを表示してください
plt.title("勉強時間とテスト成績の相関")
plt.xlabel("勉強時間")
plt.ylabel("点数")
plt.show()