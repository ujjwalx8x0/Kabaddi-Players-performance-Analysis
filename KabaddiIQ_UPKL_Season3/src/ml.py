import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

FEATURES = ["minutes_played","raid_attempts","successful_raids","touch_points","bonus_points",
            "tackle_attempts","successful_tackles","tackle_points","super_raids","super_tackles"]

def _player_features(df):
    agg = df.groupby(["player_id","player_name","team","role"], as_index=False)[FEATURES+["total_points"]].mean()
    return agg

def cluster_players(df):
    data = _player_features(df)
    cols = ["minutes_played","raid_attempts","successful_raids","tackle_attempts","successful_tackles","total_points"]
    if len(data) < 3:
        raise ValueError("At least three players are required.")
    x = data[cols].fillna(0)
    scaled = StandardScaler().fit_transform(x)
    model = KMeans(n_clusters=min(3,len(data)), random_state=42, n_init=10)
    data["style_cluster"] = model.fit_predict(scaled) + 1
    return data[["player_name","team","role","style_cluster","total_points"]].sort_values("style_cluster")

def train_baseline_model(df):
    data = df.copy().sort_values(["player_id","match_date","match_id"])
    # Previous rows for each player are used as a simple historical baseline feature.
    data["previous_points"] = data.groupby("player_id").total_points.shift(1)
    data = data.dropna(subset=["previous_points"])
    if len(data) < 8:
        raise ValueError("Not enough consecutive player-match records.")
    x = data[["previous_points","minutes_played","raid_attempts","tackle_attempts"]].fillna(0)
    y = data["total_points"]
    x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=.25,random_state=42)
    model = RandomForestRegressor(n_estimators=150,random_state=42,min_samples_leaf=1)
    model.fit(x_train,y_train)
    pred = model.predict(x_test)
    output = pd.DataFrame({"actual_points":y_test.values,"predicted_points":pred.round(1)})
    return {"mae":mean_absolute_error(y_test,pred),"predictions":output}
