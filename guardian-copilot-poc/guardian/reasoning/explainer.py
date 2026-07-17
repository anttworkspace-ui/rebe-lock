"""Reasoning Engine (Vertical 1, Slow Path): giai thich tieng Viet co ngu canh.

Guardian Agent (khong phai LLM) moi la ben lap ke hoach: no doc World Model,
Planning result, Safety verdict va Driver Profile, tong hop thanh MOT context JSON
day du, roi moi goi LLM dien giai. LLM khong duoc quyet dinh gi.

Context day cho LLM gom dung nhung gi mentor yeu cau:
    Scene (dynamic objects) · Driver · TTC · Planning (ca bang risk) · Safety (rule)
Nho vay khi BGK hoi "tai sao AI noi cau nay?", ta chi vao dung JSON da sinh ra no.

Backend:
  - "llamacpp": llama.cpp + Phi-3-mini INT4 (dat model_path trong guardian.yaml)
  - "template": deterministic fallback, demo khong chet khi thieu RAM/model
Budget Slow Path: <=2s, chay tren thread nen, khong bao gio chan Fast Path.
"""
import json
import time

from guardian.config.loader import CFG

TEMPLATES = {
    "EMERGENCY_STOP": "Nguy hiểm! {obj_cap} chỉ còn {d}m, {ttc} giây nữa va chạm. Guardian phanh khẩn cấp.",
    "FULL_BRAKE": "{obj_cap} đang giảm tốc, còn {ttc} giây tới va chạm{fatigue}{road}. Guardian phanh hết lực.",
    "PARTIAL_BRAKE_HORN": "Guardian giảm tốc từng phần và bấm còi{fatigue}{road}: phanh gấp lúc này có thể khiến xe sau tông vào mình.",
    "GRADUATED_WARNING": "Chú ý: {obj} đang tiến gần (còn {ttc} giây){fatigue}{road}. Anh/chị nên giảm tốc.",
    "NONE": "Tình huống an toàn, Guardian tiếp tục quan sát.",
}
OBJ_VI = {"vehicle": "xe phía trước", "person": "người đi bộ", "animal": "động vật",
          "static": "vật cản"}


class ReasoningEngine:
    def __init__(self, model_path: str | None = None, backend: str | None = None):
        cfg = CFG.reasoning
        want = backend or cfg["backend"]
        path = model_path or cfg["model_path"]
        self.budget_ms = cfg["slow_path_budget_ms"]
        self.backend = "template"
        self.llm = None
        if want == "llamacpp" and path:
            try:
                from llama_cpp import Llama
                self.llm = Llama(model_path=path, n_ctx=2048, verbose=False)
                self.backend = "llamacpp"
            except Exception:
                self.backend = "template"   # thieu model/RAM -> demo van chay

    def assemble_context(self, verdict: dict, world: dict) -> dict:
        """Guardian Agent tool-calls: doc World Model + Planning + Safety + Driver."""
        lead = world.get("lead")
        return {
            "scene": {
                "n_objects": len(world.get("dynamic_objects", [])),
                "lead": None if not lead else {
                    "id": lead["id"], "class": lead["cls"],
                    "distance_m": lead["position"][0],
                    "v_rel_mps": lead["velocity"][0],
                    "ttc_s": lead["ttc_s"],
                    "position_uncertainty_m": lead["pos_uncertainty_m"],
                },
                "road": world["road"]["surface"],
            },
            "driver": {
                "state": world["driver"]["driver_state"],
                "perclos": world["driver"].get("perclos"),
                "p_drowsy_calibrated": world["driver"].get("p_drowsy_calibrated"),
            },
            "vehicle": {"speed_kmh": round(world["ego_speed_mps"] * 3.6),
                        "abs": world["vehicle_health"]["abs"],
                        "battery_soh": world["vehicle_health"]["battery_soh"]},
            "safety": {"final_action": verdict["final_action"],
                       "brake_intensity": verdict["brake_intensity"],
                       "rules_triggered": verdict["rules"],
                       "reason": verdict["reason"]},
        }

    def explain(self, verdict: dict, world: dict) -> dict:
        t0 = time.perf_counter()
        ctx = self.assemble_context(verdict, world)

        if self.backend == "llamacpp":
            prompt = ("Bạn là Guardian, trợ lý an toàn trên xe VinFast. Dựa DUY NHẤT vào JSON "
                      "dưới đây, giải thích cho tài xế bằng 1-2 câu tiếng Việt, giọng bình tĩnh, "
                      "vì sao xe vừa hành động. Không bịa thêm dữ kiện.\n"
                      + json.dumps(ctx, ensure_ascii=False, indent=1))
            out = self.llm(prompt, max_tokens=96, temperature=0.3)
            text = out["choices"][0]["text"].strip()
        else:
            lead = ctx["scene"]["lead"]
            obj = OBJ_VI.get(lead["class"], "xe phía trước") if lead else "xe phía trước"
            fatigue = (", hệ thống thấy anh/chị có dấu hiệu buồn ngủ"
                       if ctx["driver"]["state"] != "ALERT" else "")
            road = ", đường đang ướt" if ctx["scene"]["road"] == "wet" else ""
            text = TEMPLATES[ctx["safety"]["final_action"]].format(
                obj=obj, obj_cap=obj.capitalize(),
                ttc=lead["ttc_s"] if lead else None,
                d=lead["distance_m"] if lead else None,
                fatigue=fatigue, road=road)

        ms = (time.perf_counter() - t0) * 1000
        return {"text": text, "context": ctx, "backend": self.backend,
                "latency_ms": ms, "within_budget": ms <= self.budget_ms}
