import json
from robin_logistics import LogisticsEnvironment

env = LogisticsEnvironment()

# --- Extract Vehicles ---
vehicles_info = []
for v in env.get_all_vehicles():
    vid = v.id
    vehicles_info.append({
        "id": vid,
        "type": getattr(v, "type", "Unknown"),
        "home_warehouse": getattr(v, "home_warehouse_id", None) or env.get_vehicle_home_warehouse(vid),
        "remaining_capacity": env.get_vehicle_remaining_capacity(vid),
        "current_load": env.get_vehicle_current_capacity(vid),
    })

# --- Extract Warehouses ---
warehouses_info = {}
for wh_id, wh in env.warehouses.items():
    warehouses_info[wh_id] = {
        "location": getattr(wh.location, "id", None),
        "inventory": getattr(wh, "sku_inventory", None) or env.get_warehouse_inventory(wh_id),
        "vehicles": [v.id for v in getattr(wh, "vehicles", [])],
    }

# --- Extract Orders ---
orders_info = {}
for order_id in env.get_all_order_ids():
    order_obj = env.orders[order_id]
    orders_info[order_id] = {
        "destination_node": getattr(order_obj, "node_id", None) or env.get_order_location(order_id),
        "items": getattr(order_obj, "requested_items", None) or env.get_order_requirements(order_id),
    }

# --- Extract SKUs ---
skus_info = {}
for sku_id, sku in env.skus.items():
    skus_info[sku_id] = {
        "weight": getattr(sku, "weight", None),
        "volume": getattr(sku, "volume", None),
    }

# --- Extract Nodes ---
nodes_info = {}
for node_id, node in env.nodes.items():
    nodes_info[node_id] = {
        "lat": getattr(node, "lat", None),
        "lon": getattr(node, "lon", None),
    }

# --- Road Network ---
road_network = env.get_road_network_data()
adjacency_list = road_network.get("adjacency_list", {})
# Optional: distances between connected nodes
distances = {}
for n1, neighbors in adjacency_list.items():
    distances[n1] = {}
    for n2 in neighbors:
        distances[n1][n2] = env.get_distance(n1, n2)

# --- Combine everything ---
data = {
    "vehicles": vehicles_info,
    "warehouses": warehouses_info,
    "orders": orders_info,
    "skus": skus_info,
    "nodes": nodes_info,
    "adjacency_list": adjacency_list,
    "distances": distances,
}

# --- Save to JSON ---
with open("env_data.json", "w") as f:
    json.dump(data, f, indent=2)

print("Environment data saved to env_data.json in readable format.")
