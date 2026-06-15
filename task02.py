import pandas as pd
import matplotlib.pyplot as plt
import japanize_matplotlib
import setuptools

from sklearn.linear_model import LinearRegression

# =========================================
# task02: CSVを読んで、傾きと切片を見てみよう
# =========================================
# 線形回帰では、直線 y = ax + b を学習します。
# a が傾き、b が切片です。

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
x = df[["hours"]]
y = df["score"]

# TODO 4: LinearRegression のモデルを作ってください
# 変数名は model にしてください。model を学習してください
model = LinearRegression()
model.fit(x,y)

# TODO 5: モデルの傾きを slope という変数に入れてください
# ヒント:
# model.coef_[0] で傾きを取り出せます
# model.coef_ は、学習した直線の傾き（x が 1 増えたときに y がどれくらい増えるか）を表します。
# [0] は、今回のように説明変数が1つだけのとき、最初の傾きを取り出すために使います。
slope = model.coef_[0]

# TODO 6: モデルの切片を intercept という変数に入れてください
# ヒント:
# model.intercept_ で切片を取り出せます
# model.intercept_ は、学習した直線の切片（x が 0 のときの y の値）を表します。
intercept = model.intercept_

# TODO 7: X に対する予測値を predicted_y という変数に入れてください
predicted_y = model.predict(x)

# TODO 8: きれいにしたデータを散布図で表示してください
plt.scatter(x,y)

# TODO 9: 回帰直線を折れ線グラフで表示してください
plt.plot(x, predicted_y)

# TODO 10: グラフのタイトル、x軸ラベル、y軸ラベルを設定してください
plt.title("勉強時間とテスト成績の相関")
plt.xlabel("勉強時間")
plt.ylabel("点数")

# TODO 11: slope と intercept を表示してください
print("傾き:",round(slope)," 切片:",round(intercept))

# TODO 12: グラフを表示してください
plt.show()