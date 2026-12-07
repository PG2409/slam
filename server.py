"""
FastAPI Server and Real-Time WebSocket Telemetry Engine for Visual-Inertial ArUco SLAM.
Provides REST APIs and sub-15ms WebSocket communication for the interactive 3D web visualizer.
Supports both Synthetic Simulation Scenarios and Real Recorded Phone Datasets (OnePlus 12R).
"""

from __future__ import annotations
import asyncio
import csv
import json
import time
from pathlib import Path
from typing import Optional, Dict, Any, List
import numpy as np
import cv2
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import uvicorn

from core.calibration import SystemCalibration, CameraCalibration
from core.pipeline import SLAMPipeline
from filters.inertial_propagator import IMUMeasurement
from scenarios.dataset_generator import DatasetGenerator, SyntheticRoom
from evaluation.metrics import EvaluationMetrics

app = FastAPI(title="Visual-Inertial ArUco SLAM System", version="2.0.0")


@app.middleware("http")
async def add_no_cache_headers(request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return response

# Setup directories
BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "ui" / "web" if (BASE_DIR / "ui" / "web").exists() else BASE_DIR / "web"
MAPS_DIR = BASE_DIR / "data" / "maps"
RECORDINGS_DIR = BASE_DIR / "data" / "recordings"

# Global System State
calib = SystemCalibration()
generator = DatasetGenerator(calib)
pipeline = SLAMPipeline(calib)

current_scenario: str = "closed_loop"
scenario_frames: List[dict] = []
scenario_imu: List[IMUMeasurement] = []
scenario_gt: Dict[str, Any] = {}
current_frame_idx: int = 0
is_running: bool = False
run_speed: float = 1.0

# WebSocket connections
connected_clients: List[WebSocket] = []


def load_recording_dataset(folder_path: Path):
    """
    Parses a recorded phone dataset (events.jsonl, frames/, sensors.csv, ground_truth.csv)
    into scenario_frames, scenario_imu, and scenario_gt for replay in the 3D visualizer.
    """
    frames = []
    imu_list = []
    gt_dict = {}

    events_file = folder_path / "events.jsonl"
    frames_dir = folder_path / "frames"

    # 1. Parse events.jsonl if available
    if events_file.exists():
        t0_ns = None
        last_acc = np.array([0.0, 0.0, 9.81], dtype=np.float64)
        last_gyr = np.zeros(3, dtype=np.float64)
        selected_keys: Dict[int, int] = {}
        meta_file = folder_path / "metadata.json"
        if meta_file.exists():
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                selected_keys = {int(k): int(v) for k, v in meta.get("selected_sensors", {}).items()}
            except Exception:
                selected_keys = {}

        with open(events_file, "r", encoding="utf-8") as f:
            for line in f:
                line_s = line.strip()
                if not line_s:
                    continue
                try:
                    ev = json.loads(line_s)
                except Exception:
                    continue

                t_ns = ev.get("timestamp_ns", 0)
                if t_ns <= 0:
                    continue
                if t0_ns is None:
                    t0_ns = t_ns

                t_sec = (t_ns - t0_ns) / 1e9
                kind = ev.get("kind")

                if kind == "sensor":
                    stype = ev.get("sensor_type")
                    skey = ev.get("sensor_key")
                    vals = ev.get("values", [])
                    if stype in (1, 4) and skey is not None:
                        selected_keys.setdefault(int(stype), int(skey))
                        if int(skey) != selected_keys[int(stype)]:
                            continue
                    if stype == 1 and len(vals) >= 3:
                        last_acc = np.array(vals[:3], dtype=np.float64)
                        imu_list.append(IMUMeasurement(timestamp=t_sec, accel=last_acc.copy(), gyro=last_gyr.copy()))
                    elif stype == 4 and len(vals) >= 3:
                        last_gyr = np.array(vals[:3], dtype=np.float64)
                        imu_list.append(IMUMeasurement(timestamp=t_sec, accel=last_acc.copy(), gyro=last_gyr.copy()))

                elif kind == "frame":
                    rel_f = ev.get("file")
                    if not rel_f and "seq" in ev:
                        rel_f = f"frames/{int(ev['seq']):010d}.jpg"
                    if rel_f:
                        img_path = folder_path / rel_f
                        if img_path.exists():
                            frames.append({
                                "timestamp": t_sec,
                                "path": str(img_path),
                                "gt_pos": None,
                                "gt_quat": None
                            })

    # 2. If no frames via events.jsonl, check frames directory directly
    if not frames and frames_dir.exists():
        jpg_files = sorted(list(frames_dir.glob("*.jpg")))
        for i, fpath in enumerate(jpg_files):
            t_sec = i * (1.0 / 30.0)
            frames.append({
                "timestamp": t_sec,
                "path": str(fpath),
                "gt_pos": None,
                "gt_quat": None
            })

    # 3. Check for ground_truth.csv
    gt_file = folder_path / "ground_truth.csv"
    if gt_file.exists():
        try:
            with open(gt_file, "r", encoding="utf-8") as gf:
                reader = csv.DictReader(gf)
                gt_rows = [(float(r["timestamp_s"]), float(r["x"]), float(r["y"]), float(r["z"])) for r in reader if "timestamp_s" in r]
                if gt_rows:
                    gt_ts = np.array([r[0] for r in gt_rows])
                    gt_xyz = np.array([[r[1], r[2], r[3]] for r in gt_rows])
                    for f in frames:
                        t = f["timestamp"]
                        idx = int(np.argmin(np.abs(gt_ts - t)))
                        if abs(gt_ts[idx] - t) < 0.2:
                            f["gt_pos"] = gt_xyz[idx].copy()
                            f["gt_quat"] = np.array([0.0, 0.0, 0.0, 1.0])
        except Exception:
            pass

    # 4. Fallback for sensor-only datasets (e.g. 20261019_164706)
    if not frames and imu_list:
        duration = imu_list[-1].timestamp if imu_list else 10.0
        fps = 30.0
        n_frames = max(10, int(duration * fps))
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(blank, f"Sensor Trace: {folder_path.name}", (40, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 2)
        cv2.putText(blank, "Inertial Tracking Mode (No Camera Frames)", (40, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 2)
        for i in range(n_frames):
            t = i / fps
            frames.append({
                "timestamp": t,
                "frame": blank.copy(),
                "gt_pos": None,
                "gt_quat": None
            })

    return frames, imu_list, gt_dict


def load_scenario(scenario_name: str, duration: float = 14.0):
    global current_scenario, scenario_frames, scenario_imu, scenario_gt, current_frame_idx, is_running, pipeline, calib
    is_running = False
    current_scenario = scenario_name

    rec_path = RECORDINGS_DIR / scenario_name
    if rec_path.is_dir():
        scenario_frames, scenario_imu, scenario_gt = load_recording_dataset(rec_path)
        w, h = 640, 480
        if scenario_frames and scenario_frames[0].get("path"):
            sample_img = cv2.imread(scenario_frames[0]["path"])
            if sample_img is not None:
                h, w = sample_img.shape[:2]
        cam = CameraCalibration(
            width=w, height=h,
            fx=500.0 * (w / 640.0), fy=500.0 * (h / 480.0),
            cx=w / 2.0, cy=h / 2.0
        )
        calib = SystemCalibration(camera=cam)
        pipeline = SLAMPipeline(calib, marker_size=0.15, dictionary_name="DICT_4X4_50")
    else:
        scenario_frames, scenario_imu, scenario_gt = generator.generate_scenario(
            scenario_name, duration_sec=duration
        )
        calib = SystemCalibration()
        pipeline = SLAMPipeline(calib, marker_size=0.25, dictionary_name="DICT_4X4_50")
        if scenario_name == "repeat_run" and "marker_gt" in scenario_gt:
            pipeline.initialize_anchors(scenario_gt["marker_gt"])

    current_frame_idx = 0
    pipeline.is_initialized = False


# Load default scenario
load_scenario("closed_loop")

# Mount Static Files
if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.middleware("http")
async def disable_browser_cache(request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
    return response


@app.get("/", response_class=HTMLResponse)
async def get_index():
    index_file = WEB_DIR / "index.html"
    if not index_file.exists():
        return HTMLResponse("<h3>Web visualizer not found. Please ensure ui/web/index.html exists.</h3>")
    return HTMLResponse(
        content=index_file.read_text(encoding="utf-8"),
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"}
    )


def get_available_recordings_info() -> List[dict]:
    recs = []
    if RECORDINGS_DIR.exists():
        for p in sorted(RECORDINGS_DIR.iterdir()):
            if p.is_dir() and p.name != "recordings":
                frames_dir = p / "frames"
                n_frames = len(list(frames_dir.glob("*.jpg"))) if frames_dir.exists() else 0
                has_events = (p / "events.jsonl").exists()
                if p.name.startswith("20261101_201927"):
                    name = f"📱 OnePlus CPH2585 Primary ({n_frames} Frames + 10 ArUco Markers)"
                elif p.name.startswith("20261023_013513"):
                    name = f"📱 OnePlus 12R Run 1 ({n_frames} Frames + IMU + ArUco)"
                elif p.name.startswith("20261023_020731"):
                    name = f"📱 OnePlus 12R Run 2 ({n_frames} Frames + IMU + ArUco)"
                elif p.name.startswith("20261019"):
                    name = "📱 OnePlus 12R Multi-Sensor IMU Trace"
                elif p.name == "synthetic":
                    name = f"💾 Recorded Benchmark ({n_frames} Frames + Mocap GT)"
                else:
                    name = f"📁 Recording: {p.name} ({n_frames} frames)"

                recs.append({
                    "id": p.name,
                    "name": name,
                    "frames_count": n_frames,
                    "has_imu": has_events,
                    "is_real_data": True
                })
    return recs


@app.get("/api/scenarios")
async def list_scenarios():
    recordings = get_available_recordings_info()
    synthetic = [
        {"id": "closed_loop", "name": "3. Closed-Loop Path (Start & Return)", "description": "Returns to origin; tests loop closure and drift correction"},
        {"id": "simple_path", "name": "1. Simple Path (Rectangular)", "description": "Continuous marker tracking, smooth translational motion"},
        {"id": "marker_loss_path", "name": "2. Marker-Loss Path (Dead-Reckoning)", "description": "Long marker blackout; tests inertial/VO drift propagation"},
        {"id": "repeat_run", "name": "4. Repeat Run (Relocalization)", "description": "Re-uses persistent map from run 1 for absolute localization"},
        {"id": "difficult_condition", "name": "5. Difficult Condition (Stress Test)", "description": "Severe camera shake, dynamic velocity changes, and high sensor noise"}
    ]
    return {
        "current": current_scenario,
        "recordings": recordings,
        "synthetic": synthetic,
        "available": synthetic + recordings
    }


@app.get("/api/status")
async def get_status():
    return {
        "status": "running" if is_running else "ready",
        "scenario": current_scenario,
        "current_frame": current_frame_idx,
        "total_frames": len(scenario_frames),
        "mapped_landmarks": len(pipeline.estimator_slam.map_mgr.landmarks),
        "loop_closures": pipeline.estimator_slam.total_loop_closures,
        "room_markers": {mid: m.position.tolist() for mid, m in generator.room.markers.items()} if hasattr(generator, "room") else {}
    }


class SelectScenarioRequest(BaseModel):
    scenario_id: str
    duration: Optional[float] = 14.0


@app.post("/api/scenario/select")
async def select_scenario(req: SelectScenarioRequest):
    load_scenario(req.scenario_id, duration=req.duration or 14.0)
    await broadcast_state()
    return {"status": "ok", "scenario": current_scenario, "total_frames": len(scenario_frames)}


@app.post("/api/scenario/{name}")
async def select_scenario_by_path(name: str):
    load_scenario(name)
    await broadcast_state()
    return {"status": "ok", "message": f"Loaded scenario: {name}", "total_frames": len(scenario_frames)}


class PlaybackControlRequest(BaseModel):
    action: str  # play, start, pause, step, reset
    speed: Optional[float] = 1.0


@app.post("/api/playback")
async def control_playback(req: PlaybackControlRequest):
    return await handle_action(req.action, req.speed)


@app.post("/api/control/{action}")
async def control_action_by_path(action: str):
    return await handle_action(action)


async def handle_action(action: str, speed: Optional[float] = 1.0):
    global is_running, run_speed, current_frame_idx
    if action in ("play", "start"):
        is_running = True
        run_speed = max(0.2, min(5.0, speed or 1.0))
        telemetry = None
    elif action == "pause":
        is_running = False
        telemetry = None
    elif action == "step":
        is_running = False
        telemetry = await process_next_frame()
    elif action == "reset":
        is_running = False
        load_scenario(current_scenario)
        telemetry = None
    else:
        raise HTTPException(status_code=400, detail=f"Unknown action: {action}")

    return {
        "status": "ok",
        "action": action,
        "is_running": is_running,
        "frame_idx": current_frame_idx,
        "total_frames": len(scenario_frames),
        "telemetry": telemetry
    }


@app.get("/api/metrics")
async def get_metrics():
    slam_met, base_met = pipeline.evaluate_run(scenario_gt.get("marker_gt", {}))
    return {
        "slam": slam_met.to_dict(),
        "baseline": base_met.to_dict(),
        "improvement_pct": {
            "ate_rmse": round((1.0 - slam_met.ate_rmse_m / max(base_met.ate_rmse_m, 1e-4)) * 100.0, 1),
            "endpoint_drift": round((1.0 - slam_met.endpoint_drift_m / max(base_met.endpoint_drift_m, 1e-4)) * 100.0, 1)
        }
    }


@app.post("/api/benchmark")
async def run_benchmark(req: Optional[dict] = None):
    scen_name = (req or {}).get("scenario_name") or current_scenario
    test_pipe = SLAMPipeline(calib)
    t0 = time.time()

    rec_path = RECORDINGS_DIR / scen_name
    if rec_path.is_dir():
        f_list, imu_list, gt = load_recording_dataset(rec_path)
    else:
        f_list, imu_list, gt = generator.generate_scenario(scen_name, duration_sec=12.0)

    for i, f_data in enumerate(f_list):
        t_cam = f_data["timestamp"]
        t_prev = f_list[i - 1]["timestamp"] if i > 0 else 0.0

        if "frame" in f_data and isinstance(f_data["frame"], np.ndarray):
            frame = f_data["frame"]
        elif "path" in f_data and f_data["path"]:
            frame = cv2.imread(f_data["path"])
            if frame is None:
                frame = np.zeros((480, 640, 3), dtype=np.uint8)
        else:
            frame = np.zeros((480, 640, 3), dtype=np.uint8)

        imu_sub = [m for m in imu_list if t_prev <= m.timestamp <= t_cam]
        test_pipe.process_frame(
            frame,
            t_cam,
            imu_sub,
            gt_pos=f_data.get("gt_pos"),
            gt_quat=f_data.get("gt_quat"),
            encode_frame_preview=False
        )

    slam_met, base_met = test_pipe.evaluate_run(gt.get("marker_gt", {}))
    return {
        "scenario": scen_name,
        "runtime_total_sec": round(time.time() - t0, 2),
        "proposed_slam": slam_met.to_dict(),
        "baseline_vio": base_met.to_dict(),
        "improvement_pct": {
            "ate_rmse": round((1.0 - slam_met.ate_rmse_m / max(base_met.ate_rmse_m, 1e-4)) * 100.0, 1),
            "endpoint_drift": round((1.0 - slam_met.endpoint_drift_m / max(base_met.endpoint_drift_m, 1e-4)) * 100.0, 1)
        }
    }


@app.get("/api/map")
async def get_map():
    return pipeline.map_mgr.to_dict()


@app.post("/api/map/save")
@app.post("/api/save_map")
async def save_map_endpoint(name: Optional[str] = "room_map.json", filename: Optional[str] = None):
    chosen_name = filename or name or "room_map.json"
    MAPS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = MAPS_DIR / chosen_name
    pipeline.map_mgr.save_map(out_path)
    return {"status": "saved", "message": f"Saved map with {len(pipeline.map_mgr.landmarks)} landmarks to {chosen_name}", "path": str(out_path)}


@app.post("/api/map/load")
@app.post("/api/load_map")
async def load_map_endpoint(name: Optional[str] = "room_map.json", filename: Optional[str] = None):
    chosen_name = filename or name or "room_map.json"
    map_path = MAPS_DIR / chosen_name
    if not map_path.exists():
        raise HTTPException(status_code=404, detail="Map file not found")
    pipeline.map_mgr.load_map(map_path)
    return {"status": "loaded", "message": f"Loaded map with {len(pipeline.map_mgr.landmarks)} landmarks", "landmarks_count": len(pipeline.map_mgr.landmarks)}


async def process_next_frame() -> Optional[dict]:
    global current_frame_idx, is_running
    if current_frame_idx >= len(scenario_frames):
        is_running = False
        return None

    f_data = scenario_frames[current_frame_idx]
    t_cam = f_data["timestamp"]
    t_prev = scenario_frames[current_frame_idx - 1]["timestamp"] if current_frame_idx > 0 else 0.0

    if "frame" in f_data and isinstance(f_data["frame"], np.ndarray):
        frame = f_data["frame"]
    elif "path" in f_data and f_data["path"]:
        frame = cv2.imread(f_data["path"])
        if frame is None:
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
    else:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

    imu_sub = [m for m in scenario_imu if t_prev <= m.timestamp <= t_cam]

    step_res = pipeline.process_frame(
        frame,
        t_cam,
        imu_sub,
        gt_pos=f_data.get("gt_pos"),
        gt_quat=f_data.get("gt_quat"),
        encode_frame_preview=True
    )

    current_frame_idx += 1
    telemetry = step_res.to_telemetry_dict()
    telemetry["frame_idx"] = current_frame_idx
    telemetry["total_frames"] = len(scenario_frames)
    telemetry["is_finished"] = (current_frame_idx >= len(scenario_frames))

    if telemetry["is_finished"]:
        is_running = False

    return telemetry


async def broadcast_state():
    if not connected_clients:
        return
    state_msg = json.dumps({
        "type": "state_update",
        "scenario": current_scenario,
        "frame_idx": current_frame_idx,
        "total_frames": len(scenario_frames),
        "is_running": is_running,
        "map": pipeline.map_mgr.to_dict() if hasattr(pipeline.map_mgr, "to_dict") else {}
    })
    for client in connected_clients[:]:
        try:
            await client.send_text(state_msg)
        except Exception:
            if client in connected_clients:
                connected_clients.remove(client)


@app.websocket("/ws/telemetry")
async def websocket_telemetry(websocket: WebSocket):
    await websocket.accept()
    if websocket not in connected_clients:
        connected_clients.append(websocket)
    try:
        # Build safe ground truth marker list
        landmarks_gt = []
        if "marker_gt" in scenario_gt:
            for mid, lm in scenario_gt["marker_gt"].items():
                if hasattr(lm, "to_dict"):
                    landmarks_gt.append(lm.to_dict())
                elif hasattr(lm, "p_WM"):
                    landmarks_gt.append({"id": mid, "pos": lm.p_WM.tolist()})
                elif isinstance(lm, (np.ndarray, list)):
                    landmarks_gt.append({"id": mid, "pos": list(lm)})

        map_dict = pipeline.map_mgr.to_dict() if hasattr(pipeline.map_mgr, "to_dict") else {}
        landmarks_list = [
            {"id": mid, "pos": lm.p_WM.tolist()}
            for mid, lm in pipeline.map_mgr.landmarks.items()
        ]

        init_pkt = {
            "type": "init",
            "scenario": current_scenario,
            "total_frames": len(scenario_frames),
            "frame_idx": current_frame_idx,
            "landmarks_gt": landmarks_gt,
            "landmarks": landmarks_list,
            "slam_history": [p.tolist() for p in pipeline.slam_positions],
            "baseline_history": [p.tolist() for p in pipeline.baseline_positions],
            "gt_history": [p.tolist() for p in pipeline.gt_positions],
            "map": map_dict
        }
        await websocket.send_text(json.dumps(init_pkt))

        while True:
            try:
                data = await asyncio.wait_for(websocket.receive_text(), timeout=1.0)
                msg = json.loads(data)
                cmd = msg.get("cmd")
                if cmd == "ping":
                    await websocket.send_text(json.dumps({"type": "pong"}))
            except asyncio.TimeoutError:
                pass
            except Exception:
                break
    except WebSocketDisconnect:
        pass
    except Exception as e:
        import traceback
        traceback.print_exc()
    finally:
        if websocket in connected_clients:
            connected_clients.remove(websocket)


@app.on_event("startup")
async def startup_event():
    asyncio.create_task(simulation_loop())


async def simulation_loop():
    global is_running
    while True:
        if is_running:
            t0 = time.time()
            telemetry = await process_next_frame()
            if telemetry is not None:
                msg = json.dumps(telemetry)
                for client in connected_clients[:]:
                    try:
                        await client.send_text(msg)
                    except Exception:
                        if client in connected_clients:
                            connected_clients.remove(client)
            else:
                finish_msg = json.dumps({"finished": True, "frame_idx": current_frame_idx, "total_frames": len(scenario_frames)})
                for client in connected_clients[:]:
                    try:
                        await client.send_text(finish_msg)
                    except Exception:
                        if client in connected_clients:
                            connected_clients.remove(client)

            dt = (time.time() - t0)
            sleep_time = max(0.01, (1.0 / (30.0 * run_speed)) - dt)
            await asyncio.sleep(sleep_time)
        else:
            await asyncio.sleep(0.05)


def run():
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=False)


if __name__ == "__main__":
    run()
