"""Run blender/build_building.py headless as a subprocess.

Blender is started fresh for every build. That costs a second or two, but each
render is isolated and reproducible, and a crash cannot take the agent down.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path

from .spec import BuildingSpec

SCRIPT = Path(__file__).resolve().parent.parent / "blender" / "build_building.py"
VIEWS = ("front", "three_quarter")           # single-building views used by the agents
SCENE_VIEWS = ("aerial", "top", "front", "three_quarter")


class BlenderError(RuntimeError):
    pass


@dataclass
class RenderResult:
    run_id: str
    out_dir: Path
    renders: dict[str, str]
    stats: dict


def blender_executable() -> str:
    exe = os.environ.get("BLENDER_PATH", "blender")
    if shutil.which(exe) is None and not Path(exe).is_file():
        raise BlenderError(
            f"Blender executable {exe!r} not found. Install Blender 4.x or set BLENDER_PATH."
        )
    return exe


class BlenderRunner:
    def __init__(self, workspace: Path, engine: str = "WORKBENCH", timeout_s: int = 180):
        self.workspace = Path(workspace).resolve()
        self.engine = engine
        self.timeout_s = timeout_s
        (self.workspace / "runs").mkdir(parents=True, exist_ok=True)
        (self.workspace / "exports").mkdir(parents=True, exist_ok=True)

    def render(
        self,
        spec: BuildingSpec,
        views: list[str] | tuple[str, ...] = ("front",),
        resolution: int = 512,
        save_blend: Path | None = None,
        run_id: str | None = None,
        massing_only: bool = False,
    ) -> RenderResult:
        bad = [v for v in views if v not in VIEWS]
        if bad:
            raise ValueError(f"unknown views {bad}; choose from {list(VIEWS)}")
        run_id = run_id or uuid.uuid4().hex[:10]
        out_dir = self.workspace / "runs" / run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        if massing_only:
            spec = spec.massing_only()
        (out_dir / "spec.json").write_text(spec.model_dump_json(indent=2))
        payload_path = out_dir / "build.json"
        payload_path.write_text(json.dumps(spec.build_payload(), indent=2))

        cmd = [
            blender_executable(), "-b", "--factory-startup", "--python", str(SCRIPT), "--",
            "--payload", str(payload_path), "--out-dir", str(out_dir),
            "--views", ",".join(views), "--resolution", str(resolution), "--engine", self.engine,
        ]
        if save_blend is not None:
            cmd += ["--save-blend", str(save_blend)]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout_s)
        except subprocess.TimeoutExpired as exc:
            raise BlenderError(f"Blender timed out after {self.timeout_s}s") from exc

        stats_path = out_dir / "stats.json"
        if proc.returncode != 0 or not stats_path.exists():
            tail = (proc.stderr or proc.stdout or "")[-2000:]
            raise BlenderError(f"Blender build failed (exit {proc.returncode}):\n{tail}")
        stats = json.loads(stats_path.read_text())
        return RenderResult(run_id=run_id, out_dir=out_dir, renders=stats["renders"], stats=stats)


def scratch_workspace() -> Path:
    return Path(tempfile.mkdtemp(prefix="pba_"))


def render_many(runner: "BlenderRunner", specs: list[BuildingSpec], views=("front",), resolution: int = 512,
                massing_only: bool = False) -> list["RenderResult | BlenderError"]:
    """Render many specs in ONE Blender process. Returns a RenderResult or a BlenderError per spec."""
    bad = [v for v in views if v not in VIEWS]
    if bad:
        raise ValueError(f"unknown views {bad}; choose from {list(VIEWS)}")
    batch_id = uuid.uuid4().hex[:10]
    jobs, dirs = [], []
    for k, spec in enumerate(specs):
        if massing_only:
            spec = spec.massing_only()
        out_dir = runner.workspace / "runs" / f"{batch_id}_{k:02d}"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "spec.json").write_text(spec.model_dump_json(indent=2))
        (out_dir / "build.json").write_text(json.dumps(spec.build_payload(), indent=2))
        jobs.append({"payload": str(out_dir / "build.json"), "out_dir": str(out_dir)})
        dirs.append(out_dir)
    batch_path = runner.workspace / "runs" / f"{batch_id}_batch.json"
    batch_path.write_text(json.dumps(jobs))
    cmd = [
        blender_executable(), "-b", "--factory-startup", "--python", str(SCRIPT), "--",
        "--batch", str(batch_path), "--views", ",".join(views), "--resolution", str(resolution),
        "--engine", runner.engine,
    ]
    timeout = runner.timeout_s + 20 * len(specs)
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return [BlenderError(f"Blender batch timed out after {timeout}s") for _ in specs]
    out: list[RenderResult | BlenderError] = []
    for k, d in enumerate(dirs):
        stats_path = d / "stats.json"
        if stats_path.exists():
            stats = json.loads(stats_path.read_text())
            out.append(RenderResult(run_id=d.name, out_dir=d, renders=stats["renders"], stats=stats))
        else:
            tail = (proc.stderr or proc.stdout or "")[-1500:]
            out.append(BlenderError(f"batch item {k} failed (exit {proc.returncode}):\n{tail}"))
    return out


def render_scene(runner: "BlenderRunner", meshes: dict[str, BuildingSpec], instances: list[tuple[str, dict]],
                 views=("aerial", "top"), resolution: int = 1024, run_id: str | None = None,
                 save_blend: Path | None = None) -> RenderResult:
    """Render many placed buildings in one scene. `meshes` maps a key to a spec (its placement is
    ignored); `instances` lists (key, placement dict). Instances with the same key share one mesh."""
    bad = [v for v in views if v not in SCENE_VIEWS]
    if bad:
        raise ValueError(f"unknown views {bad}; choose from {list(SCENE_VIEWS)}")
    missing = {k for k, _ in instances} - set(meshes)
    if missing:
        raise ValueError(f"instances refer to unknown mesh keys: {sorted(missing)[:5]}")
    run_id = run_id or f"scene_{uuid.uuid4().hex[:8]}"
    out_dir = runner.workspace / "runs" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    scene = {
        "meshes": {k: spec.build_payload() for k, spec in meshes.items()},
        "instances": [{"key": k, "placement": dict(p)} for k, p in instances],
    }
    scene_path = out_dir / "scene.json"
    scene_path.write_text(json.dumps(scene))
    cmd = [
        blender_executable(), "-b", "--factory-startup", "--python", str(SCRIPT), "--",
        "--scene", str(scene_path), "--out-dir", str(out_dir), "--views", ",".join(views),
        "--resolution", str(resolution), "--engine", runner.engine,
    ]
    if save_blend is not None:
        cmd += ["--save-blend", str(save_blend)]
    timeout = runner.timeout_s + len(instances)
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise BlenderError(f"Blender scene timed out after {timeout}s") from exc
    stats_path = out_dir / "stats.json"
    if proc.returncode != 0 or not stats_path.exists():
        tail = (proc.stderr or proc.stdout or "")[-2000:]
        raise BlenderError(f"Blender scene failed (exit {proc.returncode}):\n{tail}")
    stats = json.loads(stats_path.read_text())
    return RenderResult(run_id=run_id, out_dir=out_dir, renders=stats["renders"], stats=stats)
