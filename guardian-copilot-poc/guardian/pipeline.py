"""Asynchronous pipeline — dung thread model nhu proposal Muc 4.3.

    perception_thread   (GPU/NPU-bound, 10-30 FPS adaptive)
            |  q_scene (maxsize=2, drop-oldest: khong bao gio doi Perception)
            v
    control_thread      (CPU-bound: World Model -> Planning -> Safety -> CAN)
            |  q_events (khong chan)
            v
    slow_thread         (Reasoning miniLLM + HMI, event-driven, <=2s budget)

Bat bien: Slow Path KHONG BAO GIO giu lock cua control_thread. Neu LLM treo 2 giay,
Fast Path van chay du 20Hz. Day la ly do kien truc tach Fast/Slow Path co y nghia
that su, chu khong chi la so do tren slide.

Adaptive Compute Scheduling: tan suat perception theo muc rui ro hien tai
(NORMAL 10 FPS -> EMERGENCY 30 FPS).
"""
import queue
import threading
import time

from guardian.config.loader import CFG
from guardian.hmi.priority import driving_state, render
from guardian.planning.planner import plan
from guardian.planning.safety_kernel import SafetyKernel
from guardian.reasoning.explainer import ReasoningEngine
from guardian.vehicle.can_bus import GuardianCanBus
from guardian.world_model.world import WorldModel

FPS_BY_STATE = {"NORMAL": 10, "ATTENTIVE": 15, "FATIGUE": 15,
                "HIGH_RISK": 30, "EMERGENCY": 30}


class GuardianPipeline:
    """Chay 3 thread doc lap, giao tiep bang queue co bounded size."""

    def __init__(self, perception_fn, logger=None, scenario_name=None,
                 reasoner: ReasoningEngine | None = None, realtime: bool = False):
        # realtime=True: ngu dung nhip FPS (demo truc quan).
        # realtime=False: fast-forward — dung cho replay hang loat, CI, benchmark.
        self.realtime = realtime
        self.perception_fn = perception_fn        # () -> dict | None (None = het frame)
        self.logger = logger
        self.scenario = scenario_name

        self.world = WorldModel()
        self.kernel = SafetyKernel()
        self.reasoner = reasoner or ReasoningEngine()
        self.bus = GuardianCanBus()

        self.q_scene = queue.Queue(maxsize=2)     # drop-oldest
        self.q_events = queue.Queue()
        self.stop = threading.Event()

        self.driving_state = "NORMAL"
        self._state_lock = threading.Lock()
        self.records = []
        self.stage_latency = {"perception": [], "world_model": [], "planning": [],
                              "safety": [], "can": [], "queue_wait": [], "processing": [],
                              "fast_path": [], "slow_path": []}
        self.transitions = []
        self._last_action = None

    # ---------- thread 1: perception (GPU/NPU-bound) ----------
    def _perception_loop(self):
        while not self.stop.is_set():
            with self._state_lock:
                fps = FPS_BY_STATE[self.driving_state]     # Adaptive Compute Scheduling
            t0 = time.perf_counter()
            frame = self.perception_fn()
            if frame is None:
                self.stop.set()
                break
            frame["_t_capture"] = t0
            frame["_perception_ms"] = (time.perf_counter() - t0) * 1000
            frame["_fps_target"] = fps
            frame["_t_emit"] = time.perf_counter()
            if self.realtime:
                # Camera live: frame cu la frame VO DUNG -> drop-oldest, khong bao gio
                # de Perception cho control_thread. Tre 1 frame con hon quyet dinh cu.
                try:
                    self.q_scene.put_nowait(frame)
                except queue.Full:
                    try:
                        self.q_scene.get_nowait()
                    except queue.Empty:
                        pass
                    try:
                        self.q_scene.put_nowait(frame)
                    except queue.Full:
                        pass
            else:
                # Replay file: phai xu ly DU moi frame de ket qua tat dinh va lap lai
                # duoc (dt cua Kalman gia dinh nhip frame co dinh). Dung backpressure.
                self.q_scene.put(frame)
            if self.realtime:
                time.sleep(max(0.0, 1.0 / fps - (time.perf_counter() - t0)))

    # ---------- thread 2: control (Fast Path, deterministic) ----------
    def _control_loop(self):
        while not (self.stop.is_set() and self.q_scene.empty()):
            try:
                frame = self.q_scene.get(timeout=0.05)
            except queue.Empty:
                continue

            t_deq = time.perf_counter()
            queue_wait_ms = (t_deq - frame["_t_emit"]) * 1000
            t_wm = time.perf_counter()
            self.world.update_from_can(frame["ego_speed"])
            self.world.update_from_detections(frame["detections"])
            self.world.update_driver(frame["driver"])
            if "road" in frame:
                self.world.update_road(frame["road"])
            self.world.camera_ok = frame.get("camera_ok", True)
            snap = self.world.snapshot()
            wm_ms = (time.perf_counter() - t_wm) * 1000

            t_p = time.perf_counter()
            candidate = plan(snap)
            plan_ms = (time.perf_counter() - t_p) * 1000

            t_s = time.perf_counter()
            verdict = self.kernel.run(candidate, snap, frame.get("human_override", False))
            safety_ms = (time.perf_counter() - t_s) * 1000

            t_c = time.perf_counter()
            self.bus.send_command(verdict["final_action"], verdict["brake_intensity"], snap["ttc"])
            ecu = self.bus.ecu_receive(timeout=0.01)
            can_ms = (time.perf_counter() - t_c) * 1000

            t_end = time.perf_counter()
            fast_ms = (t_end - frame["_t_capture"]) * 1000          # wall: capture -> CAN
            proc_ms = frame["_perception_ms"] + (t_end - t_deq) * 1000  # thoi gian TINH TOAN that
            lat = {"perception": frame["_perception_ms"], "world_model": wm_ms,
                   "planning": plan_ms, "safety": safety_ms, "can": can_ms,
                   "queue_wait": queue_wait_ms, "processing": proc_ms,
                   "fast_path": fast_ms}
            for k, v in lat.items():
                self.stage_latency[k].append(v)

            state = driving_state(verdict["final_action"], snap["driver"]["driver_state"])
            with self._state_lock:
                self.driving_state = state

            if self.logger:
                self.logger.log_decision(snap, candidate, verdict, lat, self.scenario)
            self.records.append({"snap": snap, "candidate": candidate,
                                 "verdict": verdict, "lat": lat, "ecu": ecu})

            # Chi danh thuc Slow Path khi trang thai doi -> khong spam LLM
            if verdict["final_action"] != self._last_action:
                self.transitions.append((snap, candidate, verdict, lat, ecu))
                self.q_events.put((snap, verdict))
                self._last_action = verdict["final_action"]
        self.q_events.put(None)

    # ---------- thread 3: slow path (LLM + HMI, khong chan Fast Path) ----------
    def _slow_loop(self):
        while True:
            item = self.q_events.get()
            if item is None:
                break
            snap, verdict = item
            t0 = time.perf_counter()
            exp = self.reasoner.explain(verdict, snap)
            self.stage_latency["slow_path"].append((time.perf_counter() - t0) * 1000)
            self.explanations.append((snap, verdict, exp))

    def run(self, verbose: bool = True) -> dict:
        self.explanations = []
        threads = [threading.Thread(target=self._perception_loop, name="perception_thread"),
                   threading.Thread(target=self._control_loop, name="control_thread"),
                   threading.Thread(target=self._slow_loop, name="slow_thread")]
        t0 = time.perf_counter()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        wall = time.perf_counter() - t0
        self.bus.shutdown()

        if verbose:
            for (snap, cand, verdict, lat, ecu), (_, _, exp) in zip(
                    self.transitions, self.explanations):
                print(f"\n  frame {snap['frame_id']:3d} | driver={snap['driver']['driver_state']:16s} "
                      f"TTC={snap['ttc']:5.2f}s Tsafe={cand['evidence']['t_safe_s']}s "
                      f"tracks={len(snap['dynamic_objects'])}")
                print(f"    Planning  → {cand['action']} (risk={cand['chosen_risk']}, "
                      f"argmin trên {len(cand['risk_table'])} candidate)")
                print(f"    SafetyKrn → {verdict['final_action']} rules={verdict['rules']} "
                      f"({verdict['reason']})")
                if ecu:
                    print(f"    CAN       → ECU: {ecu['action']} i={ecu['brake_intensity']} "
                          f"raw=0x{ecu['raw']} | Fast Path {lat['fast_path']:.1f}ms")
                print(render(verdict["final_action"], snap["driver"]["driver_state"], exp["text"]))
        return {"wall_s": wall, "frames": len(self.records),
                "transitions": len(self.transitions)}
