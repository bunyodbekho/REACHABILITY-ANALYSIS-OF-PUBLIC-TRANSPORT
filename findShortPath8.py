import json
import os
import math
import heapq
import sys
from scipy.spatial import KDTree
import folium

try:
    sys.stdout.reconfigure(encoding='utf-8')
except:
    pass

# CONSTANTS
WALK_SPEED = 1.43
VEHICLE_SPEED = 4.13
TRANSFER_TIME = 1062
SEARCH_RADIUS = 600  # meters

RESULTS_FOLDER = "ResultsFinal"

def log(msg):
    try:
        print(msg)
    except:
        print(msg.encode("utf-8", errors="ignore").decode("utf-8"))

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# GEO FUNCTIONS
def haversine(a, b):
    lon1, lat1 = a
    lon2, lat2 = b

    R = 6371000
    phi1, phi2 = math.radians(lat1), math.radians(lat2)

    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)

    return 2 * R * math.atan2(
        math.sqrt(math.sin(dphi/2)**2 +
        math.cos(phi1)*math.cos(phi2)*math.sin(dlambda/2)**2),
        math.sqrt(1 - math.sin(dphi/2)**2)
    )

def to_meters(coords):
    return [(lon * 111320, lat * 110540) for lon, lat in coords]

def compute_time(walk, veh, transfers):
    return (walk / WALK_SPEED) + (veh / VEHICLE_SPEED) + transfers * TRANSFER_TIME

# LOAD DATA
log("[INFO] Loading data...")

bus_stations = load_json("busStations.geojson")["features"]
subway_stations = load_json("subwayStations.geojson")["features"]
bus_routes = load_json("busRoutes.geojson")["features"]
subway_routes = load_json("subwayRoutes.geojson")["features"]
hotspots = load_json("cityHotspots.json")["hotspots"]
inputs = load_json("inputLocations.geojson")["features"]

log("[INFO] Data loaded.")

# PREPARE NODES
nodes = []
node_types = {}

def add_node(coord, ntype):
    coord = tuple(coord)
    nodes.append(coord)
    node_types[coord] = ntype

for s in bus_stations:
    add_node(s["geometry"]["coordinates"], "bus")

for s in subway_stations:
    add_node(s["geometry"]["coordinates"], "subway")

for h in hotspots:
    add_node((h["longitude"], h["latitude"]), "hotspot")

coords_m = to_meters(nodes)
kdtree = KDTree(coords_m)

# BUILD GRAPH
graph = {}

def add_edge(a, b, dist, mode, route):
    graph.setdefault(a, []).append((b, dist, mode, route))

def add_route_edges(coords, mode, route_name):
    for i in range(len(coords) - 1):
        a = tuple(coords[i])
        b = tuple(coords[i + 1])
        d = haversine(a, b)

        add_edge(a, b, d, mode, route_name)
        add_edge(b, a, d, mode, route_name)

log("[INFO] Adding bus routes...")
for r in bus_routes:
    add_route_edges(r["geometry"]["coordinates"], "bus", r["properties"]["route_number"])

log("[INFO] Adding subway routes...")
for r in subway_routes:
    for line in r["geometry"]["coordinates"]:
        add_route_edges(line, "subway", r["properties"]["name_oz"])

# WALKING EDGES
log("[INFO] Creating walking edges...")
for i, node in enumerate(nodes):
    nearby = kdtree.query_ball_point(coords_m[i], SEARCH_RADIUS)

    for j in nearby:
        if i == j:
            continue
        other = nodes[j]
        d = haversine(node, other)
        add_edge(node, other, d, "walk", "walk")

log("[INFO] Graph built.")

# MAIN PROCESS
os.makedirs(RESULTS_FOLDER, exist_ok=True)
final_results = []

for f in inputs:
    sid = f["properties"]["id"]
    start = tuple(f["geometry"]["coordinates"])

    log(f"\n[INFO] Processing start point {sid}")

    folder = f"{RESULTS_FOLDER}/point_{sid}"
    os.makedirs(folder, exist_ok=True)

    # CONNECT START
    start_m = (start[0] * 111320, start[1] * 110540)
    nearby = kdtree.query_ball_point(start_m, SEARCH_RADIUS)

    if not nearby:
        log("[INFO] No nearby stops, using nearest...")
        _, idx = kdtree.query(start_m)
        nearby = [idx]

    for i in nearby:
        node = nodes[i]
        d = haversine(start, node)
        add_edge(start, node, d, "walk", "walk")

    # DIJKSTRA
    pq = [(0, start, 0, 0, 0, None, [])]
    results = {}

    while pq:
        time, node, walk_d, veh_d, transfers, prev_route, path = heapq.heappop(pq)

        if node in results:
            continue

        results[node] = (time, walk_d, veh_d, transfers, path)

        for nb, dist, mode, route in graph.get(node, []):
            new_walk = walk_d
            new_veh = veh_d
            new_transfers = transfers

            if mode == "walk":
                new_walk += dist
                new_route = None
            else:
                new_veh += dist
                new_route = route

                if prev_route and prev_route != route:
                    new_transfers += 1

            new_time = compute_time(new_walk, new_veh, new_transfers)

            heapq.heappush(
                pq,
                (new_time, nb, new_walk, new_veh, new_transfers, new_route, path + [(node, nb, mode, route)])
            )

    # OUTPUT
    txt_path = f"{folder}/{sid}.txt"
    html_path = f"{folder}/{sid}.html"

    total_times = []

    m = folium.Map(location=[start[1], start[0]], zoom_start=12)
    folium.Marker([start[1], start[0]], popup="START").add_to(m)

    with open(txt_path, "w", encoding="utf-8") as ftxt:
        for h in hotspots:
            dest = (h["longitude"], h["latitude"])

            if dest not in results:
                continue

            time, walk_d, veh_d, transfers, path = results[dest]
            total_times.append(time)

            ftxt.write(f"{h['name']}\n")
            ftxt.write(f"Walking: {walk_d:.1f} m\n")
            ftxt.write(f"Vehicle: {veh_d:.1f} m\n")
            ftxt.write(f"Transfers: {transfers}\n")
            ftxt.write(f"Time: {time:.1f} sec\n\n")

            for a, b, mode, route in path:
                color = "green" if mode == "walk" else "blue" if mode == "bus" else "red"
                folium.PolyLine([[a[1], a[0]], [b[1], b[0]]], color=color, weight=3).add_to(m)

        avg = sum(total_times) / len(total_times) if total_times else 0
        ftxt.write(f"\nAVERAGE TIME: {avg:.2f} sec\n")

    m.save(html_path)

    final_results.append((sid, start, avg))

    log(f"[INFO] Finished {sid}")

# FINAL OUTPUTS
log("\n[INFO] Writing final outputs...")

final_results.sort(key=lambda x: x[2])

with open(f"{RESULTS_FOLDER}/final_sorted.txt", "w", encoding="utf-8") as f:
    for sid, _, t in final_results:
        f.write(f"{sid}: {t:.2f} sec\n")

geo = {"type": "FeatureCollection", "features": []}

for sid, coord, t in final_results:
    geo["features"].append({
        "type": "Feature",
        "geometry": {"type": "Point", "coordinates": coord},
        "properties": {"id": sid, "avg_time": t}
    })

with open(f"{RESULTS_FOLDER}/final_results.geojson", "w", encoding="utf-8") as f:
    json.dump(geo, f, indent=2)

log("[INFO] DONE")