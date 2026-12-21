#!/usr/bin/env python3

import argparse
import json
import math
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
import habitat_sim as hs
import magnum as mn
import tempfile
from habitat_sim.utils.common import quat_rotate_vector

# HUMAN_EDITOR_V2

from habitat_sim.utils.common import quat_from_angle_axis
from insertion import scene_path

ROOT = Path(__file__).resolve().parents[2]

parser = argparse.ArgumentParser()
parser.add_argument("--scene", default="5cdEh9F2hJL")
parser.add_argument("--scene-root", type=Path,
                    default=ROOT/"data/scene_datasets/hm3d")
parser.add_argument("--scene-file", type=Path)
parser.add_argument("--dataset-config", type=Path)
parser.add_argument("--gpu", type=int, default=0)
parser.add_argument("--seed", type=int, default=100)
parser.add_argument("--step", type=float, default=0.25)
parser.add_argument("--turn", type=float, default=10)
parser.add_argument("--map-mpp", type=float, default=0.05)
parser.add_argument("--map-width", type=int, default=480)
parser.add_argument("--width", type=int, default=640)
parser.add_argument("--height", type=int, default=480)
parser.add_argument("--camera-height", type=float, default=0.88)
parser.add_argument("--hfov", type=float, default=79)

a = parser.parse_args()

scene = scene_path(a)

backend = hs.SimulatorConfiguration()
backend.scene_id = str(scene)
backend.gpu_device_id = a.gpu
backend.enable_physics = True

config = a.dataset_config

if config is None:
    for name in [
        "hm3d_annotated_basis.scene_dataset_config.json",
        "hm3d_basis.scene_dataset_config.json"
    ]:
        candidates = list(a.scene_root.rglob(name))
        if len(candidates) == 1:
            config = candidates[0]
            break

if config:
    backend.scene_dataset_config_file = str(config.resolve())

agent_cfg = hs.agent.AgentConfiguration()

sensors = []

for name, kind in [
    ("rgb", hs.SensorType.COLOR),
    ("depth", hs.SensorType.DEPTH)
]:
    spec = hs.CameraSensorSpec()
    spec.uuid = name
    spec.sensor_type = kind
    spec.sensor_subtype = hs.SensorSubType.PINHOLE
    spec.resolution = [a.height, a.width]
    spec.position = [0.0, a.camera_height, 0.0]
    spec.hfov = a.hfov
    sensors.append(spec)

agent_cfg.sensor_specifications = sensors

sim = hs.Simulator(
    hs.Configuration(backend, [agent_cfg])
)

pf = sim.pathfinder

if not pf.is_loaded:
    for nav in [
        scene.with_suffix(".navmesh"),
        scene.with_name(a.scene + ".navmesh")
    ]:
        if nav.is_file():
            pf.load_nav_mesh(str(nav))
            if pf.is_loaded:
                break

if not pf.is_loaded:
    sim.close()
    raise RuntimeError("NavMesh not loaded")

sim.seed(a.seed)
pf.seed(a.seed)

agent = sim.get_agent(0)

lo, hi = [
    np.asarray(v, dtype=float)
    for v in pf.get_bounds()
]

pos = np.asarray(
    pf.get_random_navigable_point(),
    dtype=np.float32
)

if not np.isfinite(pos).all():
    sim.close()
    raise RuntimeError("Invalid starting position")

yaw = 0.0
pitch = 0.0

MW = a.map_width
H = a.height
W = a.width
BAR = 35
FOOT = 85

mpp = max(
    a.map_mpp,
    max(hi[0]-lo[0], hi[2]-lo[2])/1200
)

map_y = None
map_raw = None
map_img = None
map_rect = None

dirty = True
depth_mode = False
drag = None
events = []
status = "Ready"

win = "Habitat Human Placement Editor V2"

tm = sim.get_object_template_manager()
rm = sim.get_rigid_object_manager()

temp = tempfile.TemporaryDirectory(prefix="habitat_human_")

templates = {}
humans = []
preview = None

selected_pose = "standing"
human_yaw = 0.0

HUMAN_DIR = ROOT / "data/humans/selected"



def update_map():
    global map_y, map_raw, map_img, map_rect

    if map_y is not None and abs(pos[1]-map_y) < 0.15:
        return

    map_y = float(pos[1])

    map_raw = np.asarray(
        pf.get_topdown_view(mpp, map_y, 0.25),
        dtype=bool
    )

    mh, mw = map_raw.shape

    if mh == 0 or mw == 0:
        raise RuntimeError("Empty NavMesh map")

    scale = min(MW/mw, H/mh)

    dw = max(1, int(round(mw*scale)))
    dh = max(1, int(round(mh*scale)))

    ox = (MW-dw)//2
    oy = (H-dh)//2

    base = np.full((mh, mw, 3), 45, np.uint8)
    base[map_raw] = (110, 180, 125)

    map_img = cv2.resize(
        base, (dw, dh),
        interpolation=cv2.INTER_NEAREST
    )

    map_rect = ox, oy, dw, dh


def apply_pose():
    state = hs.AgentState()
    state.position = pos.astype(np.float32)

    state.rotation = quat_from_angle_axis(
        math.radians(yaw),
        np.array([0., 1., 0.])
    )

    agent.set_state(state, reset_sensors=True)

    local_pitch = mn.Quaternion.rotation(
        mn.Deg(float(pitch)),
        mn.Vector3(1, 0, 0)
    )

    for sensor in agent._sensors.values():
        sensor.node.rotation = local_pitch


def world_to_map(point):
    ox, oy, dw, dh = map_rect
    mh, mw = map_raw.shape

    gx = (point[0]-lo[0])/mpp
    gz = (point[2]-lo[2])/mpp

    return (
        int(round(ox+(gx+0.5)*dw/mw-0.5)),
        int(round(oy+(gz+0.5)*dh/mh-0.5))
    )


def teleport(x, y):
    global pos, dirty, status

    ox, oy, dw, dh = map_rect

    if not (ox <= x < ox+dw and oy <= y < oy+dh):
        return

    mh, mw = map_raw.shape

    col = min(mw-1, int((x-ox)*mw/dw))
    row = min(mh-1, int((y-oy)*mh/dh))

    if not map_raw[row, col]:
        status = "Blocked: non-navigable location"
        dirty = True
        return

    target = np.array([
        lo[0]+col*mpp,
        map_y,
        lo[2]+row*mpp
    ], dtype=np.float32)

    snap = np.asarray(
        pf.snap_point(target),
        dtype=np.float32
    )

    if (
        not np.isfinite(snap).all()
        or abs(snap[1]-map_y) > 0.25
        or np.linalg.norm((snap-target)[[0,2]])
           > max(0.05, 1.5*mpp)
        or not pf.is_navigable(snap)
    ):
        status = "Invalid position"
        dirty = True
        return

    pos = snap
    status = "Teleported"
    dirty = True


def move(forward, sideways):
    global pos, dirty, status

    t = math.radians(yaw)

    f = np.array([-math.sin(t), 0, -math.cos(t)])
    r = np.array([math.cos(t), 0, -math.sin(t)])

    target = (
        pos + a.step*(forward*f + sideways*r)
    ).astype(np.float32)

    new = np.asarray(
        pf.try_step(pos, target),
        dtype=np.float32
    )

    if np.isfinite(new).all():
        if np.linalg.norm(new-pos) > 0.0001:
            pos = new
            status = "Moved"
        else:
            status = "Movement blocked"

    dirty = True



def vec3(v):
    return mn.Vector3(*map(float, v))


def get_template(pose):
    if pose in templates:
        return templates[pose]

    model = (HUMAN_DIR / f"{pose}.glb").resolve()

    if not model.is_file():
        raise FileNotFoundError(model)

    cfg = Path(temp.name) / f"{pose}.object_config.json"

    cfg.write_text(json.dumps({
        "render_asset": str(model),
        "collision_asset": str(model),
        "requires_lighting": True,
        "scale": [1.0, 1.0, 1.0]
    }))

    ids = tm.load_configs(str(cfg))

    if not ids or ids[0] < 0:
        raise RuntimeError("Template loading failed")

    templates[pose] = ids[0]

    return ids[0]


def update_human_transform(item):
    obj = item["obj"]

    rot = mn.Quaternion.rotation(
        mn.Deg(item["yaw"]),
        mn.Vector3(0, 1, 0)
    )

    obj.rotation = rot

    low, high = item["bounds"]

    corners = np.array([
        list(rot.transform_vector(
            mn.Vector3(float(x),float(y),float(z))
        ))
        for x in (low[0],high[0])
        for y in (low[1],high[1])
        for z in (low[2],high[2])
    ])

    lower = corners.min(axis=0)
    upper = corners.max(axis=0)
    center = (lower + upper) / 2

    offset = np.array([
        center[0],
        lower[1] - 0.01,
        center[2]
    ])

    translation = item["anchor"] - offset

    obj.translation = vec3(translation)

    item["translation"] = translation
    item["size"] = upper - lower


def remove_preview():
    global preview, dirty

    if preview is not None:
        rm.remove_object_by_id(
            preview["obj"].object_id
        )
        preview = None

    dirty = True


def create_preview(anchor):
    global preview, dirty, status

    tid = get_template(selected_pose)

    obj = rm.add_object_by_template_id(tid)

    if obj is None or obj.object_id < 0:
        raise RuntimeError("Human loading failed")

    try:
        obj.motion_type = hs.physics.MotionType.KINEMATIC

        obj.root_scene_node.compute_cumulative_bb()

        bb = obj.root_scene_node.cumulative_bb

        low = np.asarray(bb.min, dtype=float)
        high = np.asarray(bb.max, dtype=float)

        if not np.isfinite([low,high]).all():
            raise RuntimeError("Invalid model bounds")

        if np.any(high <= low):
            raise RuntimeError("Invalid model size")

        item = {
            "obj": obj,
            "pose": selected_pose,
            "anchor": np.asarray(anchor, dtype=float),
            "yaw": human_yaw,
            "bounds": (low,high)
        }

        update_human_transform(item)

    except Exception:
        rm.remove_object_by_id(obj.object_id)
        raise

    remove_preview()
    preview = item

    status = f"Preview: {selected_pose} | Enter to confirm"
    dirty = True


def pick_ground(u, v):
    global status, dirty

    # Construct a world-space ray from the clicked RGB pixel.
    sensor = agent.get_state().sensor_states["rgb"]

    focal = W / (2 * math.tan(math.radians(a.hfov)/2))

    local = np.array([
        (u + 0.5 - W/2) / focal,
        -(v + 0.5 - H/2) / focal,
        -1.0
    ])

    local /= np.linalg.norm(local)

    direction = quat_rotate_vector(
        sensor.rotation, local
    )

    ray = hs.geo.Ray(
        vec3(sensor.position),
        vec3(direction)
    )

    result = sim.cast_ray(ray, 15.0)

    if not result.has_hits():
        status = "Rejected: no surface hit"
        dirty = True
        return

    hit = result.hits[0]

    point = np.asarray(hit.point, dtype=float)
    normal = np.asarray(hit.normal, dtype=float)

    print(
        f"Ray hit: id={hit.object_id}, "
        f"point={point.round(3)}, "
        f"normal={normal.round(3)}",
        flush=True
    )

    if hit.object_id != getattr(hs, 'stage_id', -1):
        status = "Rejected: clicked an existing object"
        dirty = True
        return

    # Reject walls and steep surfaces.
    if normal[1] < 0.7:
        status = "Rejected: not a horizontal surface"
        dirty = True
        return

    anchor = np.asarray(
        pf.snap_point(point.astype(np.float32)),
        dtype=float
    )

    if (
        not np.isfinite(anchor).all()
        or abs(anchor[1] - point[1]) > 0.15
        or np.linalg.norm((anchor-point)[[0,2]]) > 0.15
        or not pf.is_navigable(anchor.astype(np.float32))
    ):
        status = "Rejected: surface is outside walkable floor"
        dirty = True
        return

    create_preview(anchor)


def rotate_preview(delta):
    global human_yaw, dirty, status

    human_yaw = (human_yaw + delta) % 360

    if preview is not None:
        preview["yaw"] = human_yaw

        update_human_transform(preview)

        status = f"Human yaw: {human_yaw:.1f} deg"
        dirty = True


def change_pose(pose):
    global selected_pose, status, dirty

    if not (HUMAN_DIR / f"{pose}.glb").is_file():
        status = f"Missing model: {pose}.glb"
        dirty = True
        return

    selected_pose = pose

    if preview is not None:
        anchor = preview["anchor"].copy()
        create_preview(anchor)

    status = f"Selected model: {pose}"
    dirty = True


def confirm_human():
    global preview, status, dirty

    if preview is None:
        return

    # Keep fixed at its assigned position.
    preview["obj"].motion_type = hs.physics.MotionType.KINEMATIC

    humans.append(preview)
    preview = None

    status = f"Human confirmed | Total: {len(humans)}"
    dirty = True


def undo_human():
    global status, dirty

    if humans:
        item = humans.pop()

        rm.remove_object_by_id(
            item["obj"].object_id
        )

        status = f"Human removed | Total: {len(humans)}"
        dirty = True


def save_layout():
    global status, dirty

    tag = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    out = (
        ROOT / "outputs/human_insertion/editor"
        / a.scene / "layouts"
    )

    out.mkdir(parents=True, exist_ok=True)

    data = {
        "scene": a.scene,
        "scene_file": str(scene),
        "editor_version": "V2",
        "collision_validated": False,
        "humans": [
            {
                "id": i + 1,
                "pose": item["pose"],
                "model": str(
                    (HUMAN_DIR / f'{item["pose"]}.glb')
                    .relative_to(ROOT)
                ),
                "floor_xyz_m": item["anchor"].tolist(),
                "translation_xyz_m": item["translation"].tolist(),
                "yaw_deg": item["yaw"],
                "scale": 1.0,
                "size_xyz_m": item["size"].tolist()
            }
            for i,item in enumerate(humans)
        ]
    }

    path = out / f"layout_{tag}.json"
    path.write_text(json.dumps(data, indent=2))

    status = f"Saved layout | Humans: {len(humans)}"
    dirty = True

    print("Saved:", path, flush=True)


def mouse(event, x, y, flags, param):
    global drag

    if event == cv2.EVENT_LBUTTONDOWN:
        if x < MW and BAR <= y < BAR+H:
            events.append(("map", x, y-BAR))

        elif MW <= x < MW+W and BAR <= y < BAR+H:
            events.append(("pick", x-MW, y-BAR))

    elif event == cv2.EVENT_RBUTTONDOWN:
        if x >= MW and BAR <= y < BAR+H:
            drag = (x, y)

    elif event == cv2.EVENT_RBUTTONUP:
        drag = None

    elif event == cv2.EVENT_MOUSEMOVE:
        if drag is not None:
            events.append((
                "look",
                x-drag[0],
                y-drag[1]
            ))
            drag = (x, y)


def render():
    update_map()
    apply_pose()

    obs = sim.get_sensor_observations()

    rgb = cv2.cvtColor(
        obs["rgb"][..., :3],
        cv2.COLOR_RGB2BGR
    )

    depth = np.asarray(
        obs["depth"], dtype=np.float32
    ).squeeze().copy()

    left = np.full((H, MW, 3), 25, np.uint8)

    ox, oy, dw, dh = map_rect

    left[oy:oy+dh, ox:ox+dw] = map_img

    cx, cy = world_to_map(pos)
    t = math.radians(yaw)

    end = (
        int(cx-25*math.sin(t)),
        int(cy-25*math.cos(t))
    )

    cv2.circle(left, (cx, cy), 6, (0,255,255), -1)

    cv2.arrowedLine(
        left, (cx,cy), end,
        (0,255,255), 2
    )

    # Display confirmed humans on the NavMesh.
    for i,item in enumerate(humans):
        if abs(item["anchor"][1]-map_y) > 0.35:
            continue

        hx,hy = world_to_map(item["anchor"])

        cv2.circle(left,(hx,hy),7,(40,40,240),-1)

        cv2.putText(
            left,str(i+1),(hx+8,hy),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,(255,255,255),1
        )

    if preview is not None:
        if abs(preview["anchor"][1]-map_y) <= 0.35:
            hx,hy = world_to_map(preview["anchor"])

            cv2.circle(
                left,(hx,hy),8,(255,180,40),-1
            )

    right = rgb.copy()

    if depth_mode:
        valid = np.isfinite(depth) & (depth > 0)

        vis = np.clip(
            np.where(valid, depth, 0)/5.0, 0, 1
        )

        right = cv2.applyColorMap(
            (vis*255).astype(np.uint8),
            cv2.COLORMAP_TURBO
        )

        right[~valid] = 0

    canvas = np.full(
        (BAR+H+FOOT, MW+W, 3),
        24, np.uint8
    )

    canvas[BAR:BAR+H, :MW] = left
    canvas[BAR:BAR+H, MW:] = right

    def text(s, x, y, scale=0.45):
        cv2.putText(
            canvas, s, (x,y),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale, (235,235,235),
            1, cv2.LINE_AA
        )

    text(f"NavMesh | Y={map_y:.2f} m", 10, 24)
    text(
        f"{'Depth' if depth_mode else 'RGB'} | "
        f"{selected_pose} | Humans: {len(humans)}",
        MW+10,24
    )

    text(
        f"X={pos[0]:.3f} Y={pos[1]:.3f} "
        f"Z={pos[2]:.3f} "
        f"Yaw={yaw:.1f} Pitch={pitch:.1f}",
        10, BAR+H+18
    )

    text(
        "WASD Move | Q/E Turn | I/K Pitch | J Reset | Right drag Look | "
        "Map click | T Depth | R Save | N Reset | Esc Quit",
        10, BAR+H+36, 0.42
    )

    text(
        "RGB click Place | 1/2/3 Pose | Z/X Rotate | "
        "Enter Confirm | Backspace Cancel | U Undo | P Save layout",
        10, BAR+H+55, 0.42
    )

    text(status,10,BAR+H+75)

    cv2.imshow(win, canvas)

    return rgb, depth, canvas


def save(rgb, depth, canvas):
    tag = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    out = (
        ROOT/"outputs/human_insertion/editor"
        /a.scene/"previews"/tag
    )

    out.mkdir(parents=True, exist_ok=False)

    cv2.imwrite(str(out/"rgb.png"), rgb)
    cv2.imwrite(str(out/"browser.png"), canvas)

    cv2.imwrite(
        str(out/"navmesh.png"),
        map_raw.astype(np.uint8)*255
    )

    np.save(out/"depth_m.npy", depth)

    metadata = {
        "scene": a.scene,
        "scene_file": str(scene),
        "position_xyz_m": pos.tolist(),
        "yaw_deg": yaw,
        "pitch_deg": pitch,
        "camera_height_m": a.camera_height,
        "hfov_deg": a.hfov,
        "resolution_wh": [W,H],
        "map_origin_xz_m": [float(lo[0]),float(lo[2])],
        "map_meters_per_pixel": mpp,
        "map_height_m": map_y
    }

    (out/"metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )

    print("Saved:", out, flush=True)


try:
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win, mouse)

    while True:

        while events:
            ev = events.pop(0)

            if ev[0] == "map":
                teleport(ev[1], ev[2])

            elif ev[0] == "pick":
                try:
                    pick_ground(ev[1],ev[2])
                except Exception as exc:
                    status = "Placement error: " + str(exc)
                    print(status,flush=True)
                    dirty = True

            elif ev[0] == "look":
                yaw = (yaw-ev[1]*0.18) % 360
                pitch = float(np.clip(
                    pitch-ev[2]*0.18, -75, 75
                ))
                dirty = True

        if dirty:
            rgb, depth, canvas = render()
            dirty = False

        key = cv2.waitKeyEx(15)

        if key != -1:
            key = key & 255

            if key == 27:
                break

            c = chr(key).lower()

            if c in "wasd":
                move(*{
                    "w": (1,0),
                    "s": (-1,0),
                    "a": (0,-1),
                    "d": (0,1)
                }[c])

            elif c == "q":
                yaw = (yaw+a.turn) % 360
                dirty = True

            elif c == "e":
                yaw = (yaw-a.turn) % 360
                dirty = True

            elif c == "i":
                pitch = min(75.0, pitch + 10.0)
                dirty = True

            elif c == "k":
                pitch = max(-75.0, pitch - 10.0)
                dirty = True

            elif c == "j":
                pitch = 0.0
                dirty = True

            elif c in "123":
                try:
                    change_pose({
                        "1":"standing",
                        "2":"sitting",
                        "3":"lying"
                    }[c])
                except Exception as exc:
                    status = str(exc)
                    dirty = True

            elif c == "z":
                rotate_preview(15)

            elif c == "x":
                rotate_preview(-15)

            elif key in (10,13):
                confirm_human()

            elif key in (8,127):
                remove_preview()
                status = "Preview cancelled"

            elif c == "u":
                undo_human()

            elif c == "p":
                save_layout()

            elif c == "t":
                depth_mode = not depth_mode
                dirty = True

            elif c == "r":
                save(rgb, depth, canvas)

            elif c == "n":
                sample = np.asarray(
                    pf.get_random_navigable_point(),
                    dtype=np.float32
                )
                if np.isfinite(sample).all():
                    pos = sample
                    dirty = True

        if cv2.getWindowProperty(
            win, cv2.WND_PROP_VISIBLE
        ) < 1:
            break

finally:
    cv2.destroyAllWindows()
    sim.close()
    temp.cleanup()


# HUMAN_EDITOR_V2_FIX1
