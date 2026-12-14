"""Zero-credit, isolated PLE capture regression.

Run as a script with the official PLE checkout on PYTHONPATH.
The local Docker image python:3.11-slim must already be available.
"""

import asyncio
import dataclasses
import hashlib
import json
import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import websockets

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import taskbridge
from aegis.config import HarnessConfig
from aegis.orchestrator import AEGISOrchestrator
from aegis.staging import DeliverableTransactionManager, canonical_manifest_digest
from test_aegis_suite import MockLLMServer


BASELINE = '{"dcr": 0.75, "mass": 10}'
BAD = '{"dcr": '
HEAVIER = '{"dcr": 0.70, "mass": 12}'
LIGHTER = '{"dcr": 0.70, "mass": 8}'
BASELINE_SUMMARY = "Verified baseline. Mass 10."
CANDIDATE_SUMMARY = "Verified revision. Mass 8."
CANCEL_KINDS = {
    "cancel", "partial-write", "before-publish", "publish-dispatched",
    "publish-cancel", "discard-before-delete", "discard",
}
NO_BASELINE = {"baseline-snapshot", "missing-objective"}
PUBLISHED = {"improve", "publish-cancel", "discard", "discard-before-delete"}
UNKNOWN_PUBLICATION = {"publish-dispatched", "publish-cancel"}
GATE_SOURCE = """import json, os
from pathlib import Path
paths = json.loads(os.environ["AEGIS_DELIVERABLES"])
data = json.loads(Path(next(iter(paths.values()))).read_text())
print(json.dumps({"gates": {"G1": data["dcr"] <= 1.0},
                  "objectives": {"O1": data["mass"]}}))
"""


def call(name, **arguments):
    return {"tool_calls": [{"name": name, "arguments": arguments}]}


class CaptureEnvironment:
    def __init__(self, executor):
        self.executor = executor

    async def exec(self, **kwargs):
        code, text = await self.executor.exec(**kwargs)
        return SimpleNamespace(stdout=text, return_code=code)

    async def upload_file(self, local, remote):
        await self.executor.upload(local, remote)

    async def download_file(self, remote, local):
        proc = await asyncio.create_subprocess_exec(
            "docker", "cp", f"{self.executor.container}:{remote}", local,
        )
        if await proc.wait():
            raise OSError("docker copy failed")


async def trial(Relay, executor, capture, phase, kind):
    case = f"{phase}-{kind}"
    path = f"/work/{case}.json"
    state = f"/tmp/aegis-{case}"
    optimize = phase == "optimizer"
    ledger = {
        "hard_gates": [{"id": "G1", "status": "UNVERIFIED"}],
        "deliverables": [{"path": path, "format": "json"}],
        "objectives": [{"id": "O1", "direction": "min"}],
    }
    candidate = HEAVIER if kind == "worse" else (
        LIGHTER if kind in (PUBLISHED | {"snapshot", "partial-write", "before-publish", "publish-dispatched"}) else BAD
    )
    if kind == "partial-write":
        candidate += " " * 700
    gate_source = GATE_SOURCE
    if kind == "missing-objective":
        gate_source = GATE_SOURCE.replace('{"O1": data["mass"]}', '{}')
    turns = [
        call("update_ledger", **ledger),
        {"text": "Synthetic plan."},
        call("write_file", path=path, content=BASELINE),
        call("update_ledger", hard_gates=[{"id": "G1", "status": "PASS"}]),
        call("write_file", path=f"{state}/verify_gates.py", content=gate_source),
        {"text": BASELINE_SUMMARY},
    ]
    if kind == "missing-objective":
        turns.append({"text": BASELINE_SUMMARY})
    if not optimize:
        turns.append({"text": "BLOCKER: revise synthetic report."})
    if kind not in NO_BASELINE:
        turns.append(call("write_file", path=path, content=candidate))
        turns.append(
            {"status_code": 400, "error": "synthetic fatal request"}
            if kind == "http400" else {"text": CANDIDATE_SUMMARY}
        )

    class TriggeredRelay(Relay):
        def __init__(self):
            super().__init__(executor, workdir="/work", agent_timeout_sec=21600)
            self.trigger = asyncio.Event()
            self.staged = False
            self.snapshot_failure = False

        async def dispatch(self, req):
            command = req.get("command", "")
            if ' save_snapshot ' in command and (
                (kind == "snapshot" and '"logical_prefix":' in command)
                or (kind == "baseline-snapshot" and '"logical_prefix":' not in command)
            ):
                self.snapshot_failure = True
                return {"type": "result", "id": req["id"], "ok": True,
                        "exit_code": 2, "output": "", "truncated": False}
            cleanup = command.startswith("rm -rf ") and f"{state}/candidates/" in command
            if ((kind == "publish-dispatched" and " publish_one " in command)
                    or (kind == "discard-before-delete" and cleanup)):
                self.trigger.set()
                await asyncio.Event().wait()
            result = await super().dispatch(req)
            if kind == "partial-write" and req["type"] == "write_file" and result.get("ok"):
                if len(req["content"]) == taskbridge.WRITE_CHUNK and req["content"].startswith(LIGHTER.encode()):
                    assert not req["append"]
                    self.trigger.set()
                    await asyncio.Event().wait()
            if result.get("exit_code") == 0:
                if ((kind == "before-publish" and " save_snapshot " in command and '"logical_prefix":' in command)
                        or (kind == "discard" and cleanup)):
                    self.trigger.set()
                    await asyncio.Event().wait()
                if " atomic_write " in command and f"{state}/candidates/" in command:
                    self.staged = True
                    if kind == "cancel":
                        self.trigger.set()
                elif " publish_one " in command and kind == "publish-cancel":
                    self.trigger.set()
                    # Hold back the successful rename's RPC reply.
                    await asyncio.Event().wait()
            return result

        async def _session(self, ws):
            if kind not in CANCEL_KINDS:
                return await super()._session(ws)
            traffic = asyncio.create_task(super()._session(ws))
            trigger = asyncio.create_task(self.trigger.wait())
            try:
                ready, _ = await asyncio.wait({traffic, trigger}, return_when=asyncio.FIRST_COMPLETED)
                if trigger in ready:
                    raise asyncio.TimeoutError
                return traffic.result()
            finally:
                for task in (traffic, trigger):
                    task.cancel()
                await asyncio.gather(traffic, trigger, return_exceptions=True)

    relay = TriggeredRelay()
    env = CaptureEnvironment(executor)
    before = await capture.listing(env, [path])
    with MockLLMServer(turns) as gateway:
        os.environ["MODEL_BASE_URL"] = gateway.base_url
        cfg = dataclasses.replace(
            HarnessConfig.from_env(require_endpoint=True), state_dir=state,
            enable_optimizer=optimize, enable_pe_audit=not optimize, max_fix_rounds=1,
        )

        observed = []

        async def handler(session):
            harness = AEGISOrchestrator(session, cfg)
            observed.append(harness)
            return await harness.run()

        async with websockets.serve(
            lambda ws: taskbridge._session(ws, handler), "127.0.0.1", 0,
            max_size=16 << 20, ping_interval=None,
        ) as server:
            ws = await relay.connect(f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}")
            outcome = await asyncio.wait_for(relay.run(ws, "Synthetic engineering fixture."), 45)
    assert relay.staged == (kind not in NO_BASELINE | {"partial-write"}), (case, outcome.log)
    assert not outcome.malformed and not outcome.infra
    assert outcome.done_after_cancel is (kind in CANCEL_KINDS)
    assert relay.snapshot_failure is (kind in ("snapshot", "baseline-snapshot"))

    with tempfile.TemporaryDirectory() as td:
        destination = Path(td) / "deliverables"
        capture.start(destination)
        info = await capture.capture(env, [path], before, destination, outcome.final_message)
        assert not info["error"] and not info["skipped"] and path.lstrip("/") in info["files"], info
        actual = (destination / "files" / path.lstrip("/")).read_text()
        final = (destination / "final_message.md").read_text()
    expected_file = LIGHTER if kind in PUBLISHED else BASELINE
    expected_summary = (f"Verified deliverable available at {path}." if kind in UNKNOWN_PUBLICATION else
                        CANDIDATE_SUMMARY if kind in PUBLISHED else BASELINE_SUMMARY)
    if kind in NO_BASELINE:
        expected_summary = "Unverified progress:\n" + BASELINE_SUMMARY
    assert (actual, final) == (expected_file, expected_summary), (case, actual, final, outcome.log)
    harness = observed[0]
    code, raw_ledger = await executor.exec(command=f"cat {state}/ledger.json", timeout_sec=5, cwd="/work")
    assert code == 0
    disk = json.loads(raw_ledger)
    actual_digest = hashlib.sha256(actual.encode()).hexdigest()
    manifest_digest = hashlib.sha256(f"{path}\t{len(actual.encode())}\t{actual_digest}\n".encode()).hexdigest()
    if kind in UNKNOWN_PUBLICATION:
        assert harness.tx.state == "PUBLICATION_UNKNOWN"
        assert not harness.ledger.verified_digest and harness.tx.last_verified is None
        before, after = harness.tx.pending_publication
        if kind == "publish-dispatched":
            assert not disk["verified_digest"]
            assert disk["publication"]["baseline"]["ledger"]["verified_digest"] == before.aggregate_digest
            assert disk["publication"]["candidate"]["ledger"]["verified_digest"] == after.aggregate_digest
            assert before.aggregate_digest == manifest_digest
        else:
            assert disk["verified_digest"] == after.aggregate_digest == manifest_digest
    elif kind in NO_BASELINE:
        assert harness.tx.last_verified is None and not disk["verified_digest"]
    else:
        assert disk["verified_digest"] == harness.ledger.verified_digest == manifest_digest
        assert harness.tx.last_verified.aggregate_digest == manifest_digest
        assert disk["verified_objectives"] == {"O1": 8 if kind in PUBLISHED else 10}
    print(f"{case}: {outcome.status}, correct capture and ledger state")


async def large_manifest_trial(Relay, executor):
    directory = "/work/many"
    payload = (
        "from pathlib import Path; "
        f"root = Path({directory!r}); root.mkdir(); "
        "[(root / ('%05d.txt' % i)).write_bytes(b'x') for i in range(2000)]"
    )
    code, _ = await executor.exec(command=f"python3 -c {shlex.quote(payload)}", timeout_sec=15, cwd="/work")
    assert code == 0

    async def handler(session):
        files = {
            f"{directory}/{i:05d}.txt": {"size": 1, "sha256": hashlib.sha256(b"x").hexdigest()}
            for i in range(2000)
        }
        digest = canonical_manifest_digest(files)
        tx = DeliverableTransactionManager(session, "/tmp/aegis-many")
        ok, checkpoint = await tx.commit_checkpoint(
            tag="baseline", state="BASELINE_VERIFIED", paths=[directory],
            expected_digest=digest, summary="2,000 verified fixture files",
            ledger_snapshot={"verified_digest": digest},
        )
        assert ok and checkpoint.aggregate_digest == digest and len(checkpoint.files) == 2000
        assert await tx.start_candidate("overlay")
        await tx.discard_candidate(None)
        return checkpoint.summary

    relay = Relay(executor, workdir="/work", agent_timeout_sec=120)
    async with websockets.serve(lambda ws: taskbridge._session(ws, handler), "127.0.0.1", 0) as server:
        ws = await relay.connect(f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}")
        outcome = await asyncio.wait_for(relay.run(ws, "Synthetic manifest fixture."), 45)
    assert outcome.status == "completed" and outcome.final_message == "2,000 verified fixture files"
    print("large-manifest: 2,000 entries checkpointed and staged over the official Relay")


async def main():
    from kit import capture
    from kit.relay import DockerExecutor, Relay

    taskbridge.WRITE_CHUNK = 256  # Force multipart writes with a small synthetic file.
    os.environ.update(MODEL_NAME="gemini-4-argon", MODEL_API_KEY="synthetic",
                      NO_PROXY="localhost,127.0.0.1", no_proxy="localhost,127.0.0.1")
    container = subprocess.check_output([
        "docker", "run", "-d", "--rm", "--pull", "never", "--network", "none",
        "--workdir", "/work", "python:3.11-slim", "sleep", "300",
    ], text=True).strip()
    try:
        subprocess.run(["docker", "exec", container, "touch", "/work/input-a.txt",
                        "/work/input-b.txt"], check=True)
        executor = DockerExecutor(container)
        for phase in ("optimizer", "fix"):
            for kind in ("normal", "cancel", "http400", "snapshot", "baseline-snapshot",
                         "worse", "improve", "publish-cancel", "partial-write",
                         "before-publish", "publish-dispatched", "discard-before-delete",
                         "discard", "missing-objective"):
                await trial(Relay, executor, capture, phase, kind)
        await large_manifest_trial(Relay, executor)
    finally:
        subprocess.run(["docker", "stop", "--time", "1", container], check=True,
                       stdout=subprocess.DEVNULL)


if __name__ == "__main__":
    asyncio.run(main())
