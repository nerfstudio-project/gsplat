"""Exercise the hosted approval step offline, including failures after valid API output."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

SHA = "a" * 40
GH_STUB = """
gh() {
    case "$*" in
        "api repos/org/repo/collaborators/reviewer/permission --jq .role_name")
            echo "$ROLE"
            [[ "$FAIL" != permission ]] ;;
        "api repos/org/repo/pulls/42")
            echo "$PR"
            [[ "$FAIL" != pr ]] ;;
        *) return 1 ;;
    esac
}
"""


@pytest.mark.parametrize(
    "pr,env,allowed",
    [
        pytest.param({}, {}, True, id="maintainer"),
        pytest.param({}, {"ROLE": "admin"}, True, id="admin"),
        pytest.param({"user": {"id": 7}}, {}, False, id="self-approval"),
        pytest.param({"head": {"sha": "b" * 40}}, {}, False, id="stale-head"),
        pytest.param({"draft": True}, {}, False, id="draft"),
        pytest.param({"state": "closed"}, {}, False, id="closed"),
        pytest.param({"base": {"ref": "dev"}}, {}, False, id="wrong-base"),
        pytest.param(
            {},
            {"GITHUB_REF": "refs/heads/ci/cccl-pr-42-" + "b" * 40},
            False,
            id="moved-branch",
        ),
        pytest.param({}, {"GITHUB_TRIGGERING_ACTOR": "other"}, False, id="other-actor"),
        pytest.param({}, {"ROLE": "write"}, False, id="insufficient-role"),
        pytest.param({}, {"FAIL": "permission"}, False, id="permission-api-failure"),
        pytest.param({}, {"FAIL": "pr"}, False, id="pr-api-failure"),
    ],
)
def test_gpu_dispatch(tmp_path: Path, pr: dict, env: dict, allowed: bool) -> None:
    workflow = yaml.safe_load(Path(__file__).with_name("gpu_tests.yml").read_text())
    (step,) = workflow["jobs"]["approve-cccl"]["steps"]
    pull = {
        "user": {"id": 8},
        "head": {"sha": SHA},
        "draft": False,
        "state": "open",
        "base": {"ref": "main"},
        **pr,
    }
    output = tmp_path / "output"
    output.touch()
    # Only jq is available on PATH. Never invoke a real GitHub client.
    (tmp_path / "jq").symlink_to(shutil.which("jq"))
    result = subprocess.run(
        ["/bin/bash", "-eo", "pipefail", "-c", GH_STUB + step["run"]],
        env={
            "PATH": str(tmp_path),
            "GITHUB_OUTPUT": str(output),
            "GITHUB_REPOSITORY": "org/repo",
            "GITHUB_REF": f"refs/heads/ci/cccl-pr-42-{SHA}",
            "GITHUB_SHA": SHA,
            "GITHUB_RUN_ATTEMPT": "2",
            "GITHUB_ACTOR": "reviewer",
            "GITHUB_TRIGGERING_ACTOR": "reviewer",
            "GITHUB_ACTOR_ID": "7",
            "ROLE": "maintain",
            "PR": json.dumps(pull),
            "FAIL": "",
            **env,
        },
    )
    assert (result.returncode == 0) == allowed
    assert output.read_text() == (f"sha={SHA}\nattempt=2\n" if allowed else "")


def test_gpu_job_routing() -> None:
    jobs = yaml.safe_load(Path(__file__).with_name("gpu_tests.yml").read_text())["jobs"]
    # Every job that can allocate a GPU must explicitly constrain the ref or
    # depend on the hosted approval for this exact commit and run attempt.
    gpu_jobs = {key for key, job in jobs.items() if "gpu" in job["runs-on"]}
    assert gpu_jobs == {"jit-test-debug", "aot-test-release", "cccl-pr"}
    for key in gpu_jobs - {"cccl-pr"}:
        assert jobs[key]["if"] == (
            "github.ref == 'refs/heads/main' && !github.event.repository.fork"
        )
    assert jobs["approve-cccl"]["if"] == (
        "github.event_name == 'workflow_dispatch' && !github.event.repository.fork && "
        "startsWith(github.ref, 'refs/heads/ci/cccl-')"
    )
    assert jobs["cccl-pr"]["needs"] == "approve-cccl"
    assert jobs["cccl-pr"]["if"] == (
        "needs.approve-cccl.outputs.sha == github.sha && "
        "needs.approve-cccl.outputs.attempt == github.run_attempt"
    )
