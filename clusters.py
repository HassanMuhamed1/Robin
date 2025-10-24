import json
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# ---------------- 1️⃣ Load the data from JSON ----------------
with open("env_data.json", "r") as f:
    data = json.load(f)

orders = data["orders"]
nodes = data["nodes"]
warehouses = data["warehouses"]

# ---------------- 2️⃣ Extract orders with coordinates ----------------
order_list = []
for oid, oinfo in orders.items():
    node_id = str(oinfo["destination_node"])
    if node_id in nodes:
        lat = nodes[node_id]["lat"]
        lon = nodes[node_id]["lon"]
        height = oinfo.get("height", np.random.uniform(1, 10))  # random fallback
        order_list.append({
            "order_id": oid,
            "node_id": node_id,
            "lat": lat,
            "lon": lon,
            "height": height
        })
    else:
        print(f"⚠️ Node {node_id} not found in nodes dictionary")

df_orders = pd.DataFrame(order_list)
print(f"📦 Loaded {len(df_orders)} orders")

# ---------------- 3️⃣ Initial clustering (9 clusters) ----------------
num_clusters = 9
kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
df_orders["cluster"] = kmeans.fit_predict(df_orders[["lat", "lon"]])

# ---------------- 4️⃣ Split top 3 clusters by height variance ----------------
cluster_vars = (
    df_orders.groupby("cluster")["height"].var()
    .sort_values(ascending=False)
    .head(3)
    .index
)

max_cluster_id = df_orders["cluster"].max() + 1

for c in cluster_vars:
    subset = df_orders[df_orders["cluster"] == c]
    if len(subset) > 6:  # make sure there's enough data
        kmeans_sub = KMeans(n_clusters=2, random_state=42, n_init=10)
        sub_labels = kmeans_sub.fit_predict(subset[["height"]])
        # Assign new cluster IDs
        df_orders.loc[subset.index, "cluster"] = [
            c if l == 0 else max_cluster_id for l in sub_labels
        ]
        max_cluster_id += 1

print(f"✅ Total clusters after splitting: {df_orders['cluster'].nunique()}")

# ---------------- 5️⃣ Prepare warehouse data ----------------
warehouse_list = []
for wid, winfo in warehouses.items():
    node_id = str(winfo["location"])
    if node_id in nodes:
        warehouse_list.append({
            "warehouse_id": wid,
            "lat": nodes[node_id]["lat"],
            "lon": nodes[node_id]["lon"]
        })

df_warehouses = pd.DataFrame(warehouse_list)
print(f"🏭 Loaded {len(df_warehouses)} warehouses")

# ---------------- 6️⃣ Plot clusters + warehouses ----------------
plt.figure(figsize=(10, 8))
plt.scatter(df_orders["lon"], df_orders["lat"], c=df_orders["cluster"], cmap="tab20", s=50, label="Orders")
plt.scatter(df_warehouses["lon"], df_warehouses["lat"], c="red", marker="*", s=250, label="Warehouses")
plt.title(f"📍 Order Clusters (9 base + split high-variance clusters)")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.legend()
plt.show()

# ---------------- 7️⃣ Assign nearest warehouse per cluster ----------------
cluster_centers = df_orders.groupby("cluster")[["lat", "lon"]].mean().reset_index()
assignments = {}

for _, row in cluster_centers.iterrows():
    distances = np.sqrt((df_warehouses["lat"] - row["lat"])**2 + (df_warehouses["lon"] - row["lon"])**2)
    nearest_wh = df_warehouses.loc[distances.idxmin(), "warehouse_id"]
    assignments[row["cluster"]] = nearest_wh

df_orders["assigned_warehouse"] = df_orders["cluster"].map(assignments)

# ---------------- 8️⃣ Save results ----------------
df_orders.to_csv("clustered_orders_with_splits.csv", index=False)
print("✅ Saved clustered orders with warehouse assignment → clustered_orders_with_splits.csv")

# ---------------- 9️⃣ Summary ----------------
summary = df_orders.groupby("cluster").agg(
    num_orders=("order_id", "count"),
    mean_height=("height", "mean"),
    assigned_warehouse=("assigned_warehouse", "first")
).reset_index()

print("\n🗺️ Cluster Summary:")
print(summary)