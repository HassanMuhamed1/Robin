import json
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import heapq

# ---------------- 1️⃣ Load data ----------------
with open("env_data.json", "r") as f:
    data = json.load(f)

orders = data["orders"]
nodes = data["nodes"]
warehouses = data["warehouses"]
adjacency_list = data["adjacency_list"]
distances = data["distances"]

# ---------------- 2️⃣ Extract orders with coordinates ----------------
order_list = []
for oid, oinfo in orders.items():
    node_id = str(oinfo["destination_node"])
    if node_id in nodes:
        lat = nodes[node_id]["lat"]
        lon = nodes[node_id]["lon"]
        height = oinfo.get("height", np.random.uniform(1, 10))  # fallback if height missing
        order_list.append({
            "order_id": oid,
            "lat": lat,
            "lon": lon,
            "height": height,
            "node_id": node_id
        })
    else:
        print(f"⚠️ Node {node_id} not found in nodes dictionary")

df_orders = pd.DataFrame(order_list)
print(f"📦 Loaded {len(df_orders)} orders")
# ---------------- 3️⃣ Cluster orders ----------------
num_clusters = 9
kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
df_orders["cluster"] = kmeans.fit_predict(df_orders[["lat", "lon"]])

# ---------------- 5️⃣ Prepare warehouse data ----------------
warehouse_list = []
for wid, winfo in warehouses.items():
    node_id = str(winfo["location"])  # get node ID
    if node_id in nodes:
        warehouse_list.append({
            "warehouse_id": wid,
            "lat": nodes[node_id]["lat"],
            "lon": nodes[node_id]["lon"]
        })
    else:
        print(f"⚠️ Warehouse {wid} node {node_id} not found in nodes dictionary")

df_warehouses = pd.DataFrame(warehouse_list)
print(f"🏭 Loaded {len(df_warehouses)} warehouses")
# ---------------- 5️⃣ Plot clusters + warehouses ----------------
plt.figure(figsize=(10, 8))
plt.scatter(df_orders["lon"], df_orders["lat"], c=df_orders["cluster"], cmap="tab20", s=50, label="Orders")
plt.scatter(df_warehouses["lon"], df_warehouses["lat"], c="red", marker="*", s=250, label="Warehouses")
plt.title(f"📍 Order Clusters")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.legend()
plt.show()

# ---------------- 6️⃣ A* Algorithm ----------------
def heuristic(node1, node2):
    # Euclidean distance between nodes as heuristic
    n1, n2 = nodes[node1], nodes[node2]
    return np.sqrt((n1["lat"] - n2["lat"])**2 + (n1["lon"] - n2["lon"])**2)

def a_star(start, goal):
    open_set = [(0, start)]
    came_from = {}
    g_score = {start: 0}

    while open_set:
        _, current = heapq.heappop(open_set)
        if current == goal:
            # reconstruct path
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            return path[::-1]

        for neighbor in adjacency_list.get(str(current), []):
            tentative_g = g_score[current] + distances[str(current)].get(str(neighbor), np.inf)
            if neighbor not in g_score or tentative_g < g_score[neighbor]:
                g_score[neighbor] = tentative_g
                f_score = tentative_g + heuristic(neighbor, goal)
                heapq.heappush(open_set, (f_score, neighbor))
                came_from[neighbor] = current
    return None

# ---------------- 7️⃣ Assign nearest warehouse per cluster using A* ----------------
cluster_centers = df_orders.groupby("cluster")[["lat", "lon"]].mean().reset_index()
assignments = {}

for _, row in cluster_centers.iterrows():
    best_cost = np.inf
    best_wh = None
    best_path_nodes = None
    for _, wh in df_warehouses.iterrows():
        path = a_star(wh["node_id"], df_orders.iloc[df_orders["cluster"] == row["cluster"]]["node_id"].iloc[0])
        if path:
            # Compute total distance
            total_distance = sum(distances[str(path[i])][str(path[i+1])] for i in range(len(path)-1))
            if total_distance < best_cost:
                best_cost = total_distance
                best_wh = wh["warehouse_id"]
                best_path_nodes = path
    assignments[row["cluster"]] = {"warehouse": best_wh, "path_nodes": best_path_nodes}

df_orders["assigned_warehouse"] = df_orders["cluster"].map(lambda c: assignments[c]["warehouse"])
df_orders["path_nodes"] = df_orders["cluster"].map(lambda c: assignments[c]["path_nodes"])

# ---------------- 8️⃣ Save results ----------------
df_orders.to_csv("clustered_orders_with_astar.csv", index=False)
print("✅ Saved clustered orders with A* paths → clustered_orders_with_astar.csv")

# ---------------- 9️⃣ Summary ----------------
summary = df_orders.groupby("cluster").agg(
    num_orders=("order_id", "count"),
    mean_height=("height", "mean"),
    assigned_warehouse=("assigned_warehouse", "first")
).reset_index()
print("\n🗺️ Cluster Summary:")
print(summary)