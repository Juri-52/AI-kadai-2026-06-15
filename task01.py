import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# =========================================
# task01: CSVを読んで、はじめての予測
# =========================================
# 勉強時間からテストの点数を予測します。

# TODO 1: study_scores_dirty.csv を読み込んでください
# 変数名は df にしてください

# TODO 2: 重複している行を削除してください

# TODO 3: hours の「時間」を削除して、数値に変換してください

# TODO 4: score を数値に変換してください

# TODO 5: 欠損値がある行を削除してください
# きれいにしたデータは df_clean という変数に入れてください

# TODO 6: 説明変数 X と目的変数 y を作ってください
# X は df_clean[["hours"]]、y は df_clean["score"] にしてください

# TODO 7: LinearRegression のモデルを作ってください
# 変数名は model にしてください

# TODO 8: model を学習してください

# TODO 9: 6時間勉強したときの点数を予測してください
# 結果は predicted_score という変数に入れてください
# ヒント:
# predict() の結果はリストのような形になります。
# predicted_score = model.predict([[6]])

# TODO 10: きれいにしたデータを散布図で表示してください

# TODO 11: 6時間の予測点も同じグラフに表示してください
# ヒント:
# plt.scatter([6], predicted_score)

# TODO 12: グラフのタイトル、x軸ラベル、y軸ラベルを設定してください

# TODO 13: predicted_score を表示してください

# TODO 14: グラフを表示してください
