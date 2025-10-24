import json
import pandas as pd
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# ---------- 1. Load the data ----------
# Replace this with loading your actual JSON file if needed
with open("env_data.json", "r") as f:
    data = json.load(f)

orders = data["orders"]
nodes = data["nodes"]
warehouses = data["warehouses"]

# ---------- 2. Extract order coordinates ----------
order_list = []
for oid, oinfo in orders.items():
    node_id = str(oinfo["destination_node"])
    if node_id in nodes:
        lat = nodes[node_id]["lat"]
        lon = nodes[node_id]["lon"]
        order_list.append({
            "order_id": oid,
            "node_id": node_id,
            "lat": lat,
            "lon": lon
        })
    else:
        print(f"⚠️ Node {node_id} not found in nodes dictionary")

df_orders = pd.DataFrame(order_list)
print("\n📦 Orders with coordinates:")
print(df_orders.head())

# ---------- 3. Apply KMeans clustering ----------
num_clusters = 9  # You can change this to 12, 6, etc.
kmeans = KMeans(n_clusters=num_clusters, random_state=42)
df_orders["cluster"] = kmeans.fit_predict(df_orders[["lat", "lon"]])

# ---------- 4. Visualize clusters ----------
plt.figure(figsize=(8, 6))
plt.scatter(df_orders["lon"], df_orders["lat"], c=df_orders["cluster"], cmap="tab10", s=60)
plt.title(f"Order Clusters ({num_clusters} clusters)")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.show()

# ---------- 5. Show cluster summary ----------
cluster_summary = df_orders.groupby("cluster")["order_id"].count().reset_index(name="num_orders")
print("\n🗺️ Cluster Summary:")
print(cluster_summary)

# ---------- 6. Save clustered orders ----------
df_orders.to_csv("clustered_orders.csv", index=False)
print("\n✅ Clustered orders saved to clustered_orders.csv")

# ---------- 7. (Optional) Assign warehouse per cluster ----------
warehouse_list = []
for wh_id, wh_info in warehouses.items():
    node_id = str(wh_info["location"])
    if node_id in nodes:
        warehouse_list.append({
            "warehouse_id": wh_id,
            "lat": nodes[node_id]["lat"],
            "lon": nodes[node_id]["lon"]
        })

df_warehouses = pd.DataFrame(warehouse_list)

# Assign nearest warehouse for each cluster center
cluster_centers = pd.DataFrame(kmeans.cluster_centers_, columns=["lat", "lon"])
assignments = []

for i, center in cluster_centers.iterrows():
    df_warehouses["distance"] = ((df_warehouses["lat"] - center["lat"])**2 + 
                                 (df_warehouses["lon"] - center["lon"])**2)**0.5
    nearest_wh = df_warehouses.loc[df_warehouses["distance"].idxmin(), "warehouse_id"]
    assignments.append(nearest_wh)

df_orders["assigned_warehouse"] = df_orders["cluster"].apply(lambda x: assignments[x])

print("\n🏭 Warehouse assigned per cluster:")
print(df_orders[["order_id", "cluster", "assigned_warehouse"]].head())

# Save final mapping
df_orders.to_csv("clustered_orders_with_warehouses.csv", index=False)
print("\n✅ Saved clustered orders with warehouse assignment.")