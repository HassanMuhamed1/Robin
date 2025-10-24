# # =====================================================
# # 🚀 Smart Logistics Clustering (Auto-switch: HDBSCAN ↔ KMeans)
# # Reads directly from JSON file and plots optimized clusters
# # =====================================================

# import json
# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# from sklearn.preprocessing import StandardScaler
# from sklearn.cluster import KMeans
# from sklearn.metrics import silhouette_score
# import hdbscan

# # ---------------- 1️⃣ Load the JSON data ----------------
# with open("env_data.json", "r") as f:
#     data = json.load(f)

# orders = data["orders"]
# nodes = data["nodes"]
# warehouses = data["warehouses"]

# # ---------------- 2️⃣ Extract orders with coordinates ----------------
# order_list = []
# for oid, oinfo in orders.items():
#     node_id = str(oinfo["destination_node"])
#     if node_id in nodes:
#         lat = nodes[node_id]["lat"]
#         lon = nodes[node_id]["lon"]
#         height = oinfo.get("height", np.random.uniform(1, 10))  # fallback metric
#         order_list.append({
#             "order_id": oid,
#             "node_id": node_id,
#             "lat": lat,
#             "lon": lon,
#             "height": height
#         })
#     else:
#         print(f"⚠️ Node {node_id} not found in nodes dictionary")

# df_orders = pd.DataFrame(order_list)
# print(f"📦 Loaded {len(df_orders)} orders")

# # ---------------- 3️⃣ Prepare features ----------------
# X = df_orders[["lat", "lon", "height"]].values
# X_scaled = StandardScaler().fit_transform(X)

# # ---------------- 4️⃣ Try HDBSCAN first ----------------
# print("\n🔍 Trying HDBSCAN clustering...")
# clusterer = hdbscan.HDBSCAN(min_cluster_size=5, min_samples=1, metric='euclidean')
# labels = clusterer.fit_predict(X_scaled)

# unique_clusters = np.unique(labels[labels >= 0])
# n_clusters = len(unique_clusters)

# if n_clusters == 0:
#     print("⚠️ HDBSCAN found no clusters, switching to optimized KMeans...")
    
#     # Try multiple KMeans cluster counts and choose the best by silhouette score
#     best_score = -1
#     best_k = 2
#     for k in range(2, min(15, len(df_orders))):  # adaptive range
#         kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
#         labels_k = kmeans.fit_predict(X_scaled)
#         score = silhouette_score(X_scaled, labels_k)
#         if score > best_score:
#             best_score = score
#             best_k = k
#             best_labels = labels_k
#             best_kmeans = kmeans
    
#     df_orders["cluster"] = best_labels
#     n_clusters = best_k
#     print(f"✅ Using KMeans with {best_k} clusters (silhouette={best_score:.3f})")
# else:
#     df_orders["cluster"] = labels
#     print(f"✅ HDBSCAN found {n_clusters} clusters + noise points")

# # ---------------- 5️⃣ Extract warehouses ----------------
# warehouse_list = []
# for wid, winfo in warehouses.items():
#     node_id = str(winfo["location"])
#     if node_id in nodes:
#         warehouse_list.append({
#             "warehouse_id": wid,
#             "lat": nodes[node_id]["lat"],
#             "lon": nodes[node_id]["lon"]
#         })

# df_warehouses = pd.DataFrame(warehouse_list)
# print(f"🏭 Loaded {len(df_warehouses)} warehouses")

# # ---------------- 6️⃣ Assign nearest warehouse per cluster ----------------
# cluster_centers = (
#     df_orders.groupby("cluster")[["lat", "lon"]].mean().reset_index()
# )

# assignments = {}
# for _, row in cluster_centers.iterrows():
#     distances = np.sqrt((df_warehouses["lat"] - row["lat"])**2 + (df_warehouses["lon"] - row["lon"])**2)
#     nearest_wh = df_warehouses.loc[distances.idxmin(), "warehouse_id"]
#     assignments[row["cluster"]] = nearest_wh

# df_orders["assigned_warehouse"] = df_orders["cluster"].map(assignments)

# # ---------------- 7️⃣ Plot clusters + warehouses ----------------
# plt.figure(figsize=(10, 8))
# mask_noise = df_orders["cluster"] == -1
# plt.scatter(df_orders.loc[~mask_noise, "lon"], df_orders.loc[~mask_noise, "lat"],
#             c=df_orders.loc[~mask_noise, "cluster"], cmap="tab20", s=50, label="Orders")
# if mask_noise.any():
#     plt.scatter(df_orders.loc[mask_noise, "lon"], df_orders.loc[mask_noise, "lat"],
#                 c="gray", s=25, label="Noise")
# plt.scatter(df_warehouses["lon"], df_warehouses["lat"],
#             c="red", marker="*", s=250, edgecolors="black", label="Warehouses")
# plt.title(f"📍 Optimized Clusters ({n_clusters} groups)")
# plt.xlabel("Longitude")
# plt.ylabel("Latitude")
# plt.legend()
# plt.show()

# # ---------------- 8️⃣ Save results ----------------
# df_orders.to_csv("smart_optimized_clusters.csv", index=False)
# print("💾 Saved to smart_optimized_clusters.csv")

# # ---------------- 9️⃣ Summary ----------------
# summary = (
#     df_orders[df_orders["cluster"] != -1]
#     .groupby("cluster")
#     .agg(
#         num_orders=("order_id", "count"),
#         mean_height=("height", "mean"),
#         assigned_warehouse=("assigned_warehouse", "first")
#     )
#     .reset_index()
# )

# print("\n🗺️ Cluster Summary:")
# print(summary)
import json
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances_argmin_min
import matplotlib.pyplot as plt

# ---------- 1. Load data ----------
with open("env_data.json", "r") as f:
    data = json.load(f)

orders = data["orders"]
nodes = data["nodes"]
warehouses = data["warehouses"]
vehicles = data["vehicles"]
skus = data["skus"]

# ---------- 2. Extract order info ----------
order_list = []
for oid, oinfo in orders.items():
    node_id = str(oinfo["destination_node"])
    if node_id not in nodes:
        continue
    lat = nodes[node_id]["lat"]
    lon = nodes[node_id]["lon"]
    items = oinfo["items"]

    total_weight = sum(skus[it]["weight"] * qty for it, qty in items.items())
    total_volume = sum(skus[it]["volume"] * qty for it, qty in items.items())

    order_list.append({
        "order_id": oid,
        "node_id": node_id,
        "lat": lat,
        "lon": lon,
        "weight": total_weight,
        "volume": total_volume
    })

df_orders = pd.DataFrame(order_list)

# ---------- 3. Compute total capacity per warehouse ----------
warehouse_capacity = {}
for wh_id, wh_info in warehouses.items():
    total_weight_cap = 0
    total_volume_cap = 0
    for v_id in wh_info["vehicles"]:
        vdata = next(v for v in vehicles if v["id"] == v_id)
        w_cap, vol_cap = vdata["remaining_capacity"]
        total_weight_cap += w_cap
        total_volume_cap += vol_cap
    warehouse_capacity[wh_id] = {
        "total_weight_cap": total_weight_cap,
        "total_volume_cap": total_volume_cap
    }

# ---------- 4. Evaluate clustering results ----------
results = []
for k in range(4, 13):
    kmeans = KMeans(n_clusters=k, random_state=42)
    df_orders["cluster"] = kmeans.fit_predict(df_orders[["lat", "lon"]])
    centers = pd.DataFrame(kmeans.cluster_centers_, columns=["lat", "lon"])

    # total intra-cluster distance
    _, distances = pairwise_distances_argmin_min(kmeans.cluster_centers_, df_orders[["lat", "lon"]])
    total_distance = np.sum(distances)

    # compute weight and volume per cluster
    cluster_stats = df_orders.groupby("cluster")[["weight", "volume"]].sum().reset_index()

    # feasibility: total per cluster <= one warehouse capacity
    feasible_clusters = 0
    for _, row in cluster_stats.iterrows():
        feasible = any(
            row["weight"] <= wh["total_weight_cap"] and row["volume"] <= wh["total_volume_cap"]
            for wh in warehouse_capacity.values()
        )
        feasible_clusters += int(feasible)

    feasible_ratio = feasible_clusters / k
    results.append({
        "K": k,
        "TotalDistance": total_distance,
        "FeasibleClusters": feasible_clusters,
        "FeasibilityRatio": feasible_ratio
    })

df_results = pd.DataFrame(results)
best_row = df_results[df_results["FeasibilityRatio"] == 1.0].sort_values("TotalDistance").head(1)

print("\n📊 Cluster Evaluation Summary:")
print(df_results)
print("\n✅ Best K (lowest distance & fully feasible):")
print(best_row)

# ---------- 5. Plot results ----------
plt.figure(figsize=(8, 5))
plt.plot(df_results["K"], df_results["TotalDistance"], marker="o")
plt.title("Total Distance vs Number of Clusters")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Total Distance")
plt.grid(True)
plt.show()

# ---------- 6. Save results ----------
df_results.to_csv("cluster_evaluation_summary.csv", index=False)
print("\n✅ Results saved to cluster_evaluation_summary.csv")
