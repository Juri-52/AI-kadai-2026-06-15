import pandas as pd
import matplotlib.pyplot as plt
import japanize_matplotlib
import setuptools

from sklearn.linear_model import LinearRegression

# =========================================
# task03: 別のCSVで、新しいデータをいくつか予測しよう
# =========================================
# 部屋の広さから家賃を予測します。

# TODO 1: rooms_dirty.csv を読み込み、データをきれいにしてください
#   - 変数名は df にしてください
#   - room_size の「㎡」を削除して、数値に変換してください
#   - rent の「万円」を削除して、数値に変換してください
#   - 重複している行と欠損値がある行を削除してください
#   - きれいにしたデータは df_clean という変数に入れてください
df = pd.read_csv("rooms_dirty.csv")
df["room_size"] = df["room_size"].astype(str).str.replace("㎡","",regex=False)
df["room_size"] = pd.to_numeric(df["room_size"],errors="coerce")
df["rent"] = df["rent"].astype(str).str.replace("万円","",regex=False)
df["rent"] = pd.to_numeric(df["rent"],errors="coerce")
df = df.drop_duplicates(keep="last")
df = df.dropna()
df_clean = df
print(df_clean)

# TODO 2: 説明変数 X と目的変数 y を作ってください
#   - X は df_clean[["room_size"]] にしてください
#   - y は df_clean["rent"] にしてください
x = df_clean[["room_size"]]
y = df_clean["rent"]

# TODO 3: LinearRegression のモデルを作って、学習してください
#   - 変数名は model にしてください
#   - model を学習してください
model = LinearRegression()
model.fit(x,y)

# TODO 4: 55平方メートル、60平方メートル、65平方メートルの家賃を予測してください
#   - 予測したいデータは new_rooms という変数に入れてください
#   - 予測結果は predicted_rents という変数に入れてください
new_rooms = model.predict([[55],[60],[65]])
predicted_rents = [55,60,65]

# TODO 5: 元のデータと予測結果をグラフで表示してください
#   - 元のデータを散布図で表示してください
#   - 予測した新しいデータも同じグラフに表示してください
#   - グラフのタイトル、x軸ラベル、y軸ラベルを設定してください
#   - グラフを表示してください
plt.scatter(x,y)
plt.scatter(predicted_rents,new_rooms)
plt.title("面積と家賃の相関")
plt.xlabel("面積")
plt.ylabel("家賃")
plt.show()