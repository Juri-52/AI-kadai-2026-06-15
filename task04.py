import pandas as pd
import matplotlib.pyplot as plt
import japanize-matplotlib
import setuptools

from sklearn.linear_model import LinearRegression

# =========================================
# task04: CSVのデータと回帰直線をグラフにしよう
# =========================================
# 勉強時間と点数の関係を散布図で表示し、
# 学習した直線も同じグラフに表示します。

# TODO 1: study_scores_dirty.csv を読み込んでください
# 変数名は df にしてください

# TODO 2: task01 と同じようにデータをきれいにしてください
# きれいにしたデータは df_clean という変数に入れてください

# TODO 3: 説明変数 X と目的変数 y を作ってください

# TODO 4: LinearRegression のモデルを作ってください
# 変数名は model にしてください。model を学習してください

# TODO 5: きれいにしたデータを散布図で表示してください
# - X に対する予測値を predicted_y という変数に入れてください

# TODO 7: 回帰直線を折れ線グラフで表示してください

# TODO 8: グラフのタイトル、x軸ラベル、y軸ラベルを設定してください。グラフを表示してください
