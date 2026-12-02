# Copyright (c) 2026, Lu Lu
import json
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest import mock

import yaml

ROOT = Path(__file__).resolve().parents[2]
runner = runpy.run_path(str(ROOT / "ci/run_a5.py"))


class GateTests(unittest.TestCase):
    def test_jit_dependencies_use_trusted_urls_and_pr_gitlinks(self):
        prepare = runner["prepare_jit_dependencies"]
        source, output = Path("/ci/source"), Path("/ci/output")
        names = ("third-party/deep_jit", "third-party/fmt")
        calls = []

        def git(args, *, env, text):
            self.assertNotIn("LD_LIBRARY_PATH", env)
            self.assertNotIn("LD_PRELOAD", env)
            calls.append(args)
            if args[3] == "remote":
                name = Path(args[2]).relative_to(source).as_posix()
                if len(args) == 4:
                    return "origin\nalternate\n"
                self.assertEqual(args[4], "set-url")
                self.assertIn(args[5], {"origin", "alternate"})
                self.assertEqual(args[6], f"https://trusted.example/{Path(name).name}.git")
                return ""
            self.assertEqual(args[3:6], ["config", "--blob=HEAD:.gitmodules", "--get"])
            key = args[-1]
            name = key.removeprefix("submodule.").rsplit(".", 1)[0]
            if key.endswith(".path"):
                self.assertEqual(args[2], str(source))
                return name
            self.assertEqual(args[2], str(ROOT))
            return f"https://trusted.example/{Path(name).name}.git"

        for reused in (False, True):
            calls.clear()
            with self.subTest(reused=reused), mock.patch.object(Path, "exists", return_value=reused):
                with mock.patch.object(prepare.__globals__["subprocess"], "check_output", side_effect=git):
                    with mock.patch.dict(prepare.__globals__, run=mock.Mock()) as scope:
                        prepare(
                            source, output, {"PATH": "/usr/bin", "LD_LIBRARY_PATH": "/sdk", "LD_PRELOAD": "/driver"}
                        )
                        command = scope["run"].call_args.args[0]
                        self.assertEqual(command[-7:], ["submodule", "update", "--init", "--checkout", "--", *names])
                        for name in names:
                            self.assertIn(
                                f"submodule.{name}.url=https://trusted.example/{Path(name).name}.git", command
                            )
                        self.assertNotIn("--remote", command)
                        self.assertNotIn("--recursive", command)
                        self.assertEqual(scope["run"].call_args.kwargs["env"], {"PATH": "/usr/bin"})
                        self.assertEqual(scope["run"].call_args.kwargs["log"], output / "jit-dependencies.log")
            self.assertEqual(len(calls), 10 if reused else 4)

    def test_jit_dependency_path_changes_fail_before_fetch(self):
        prepare = runner["prepare_jit_dependencies"]
        with mock.patch.object(prepare.__globals__["subprocess"], "check_output", return_value="other/path"):
            with mock.patch.dict(prepare.__globals__, run=mock.Mock()) as scope:
                with self.assertRaisesRegex(ValueError, "Unexpected JIT dependency path"):
                    prepare(Path("/ci/source"), Path("/ci/output"), {})
                scope["run"].assert_not_called()

    def test_device_and_port_configuration(self):
        good = dict(
            DEEPEP_CI_DEVICES="0,1", DEEPEP_CI_MASTER_PORT="19090", DEEPEP_CI_SHMEM_PORT="19091", CI_MODE="quick"
        )
        self.assertEqual(runner["configuration"](good), (2, [19090, 19091]))
        self.assertEqual(runner["configuration"](good | {"CI_MODE": "auto"}), (2, [19090, 19091]))
        for key, value in (
            ("DEEPEP_CI_DEVICES", ""),
            ("DEEPEP_CI_DEVICES", "0,00"),
            ("DEEPEP_CI_DEVICES", "0,1,2"),
            ("DEEPEP_CI_DEVICES", "0,x"),
            ("DEEPEP_CI_MASTER_PORT", "19091"),
            ("DEEPEP_CI_MASTER_PORT", "1"),
            ("CI_MODE", "scoped"),
        ):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                runner["configuration"](good | {key: value})

    def test_matrix_runs_independent_dispatch_and_combine_checks(self):
        for world in (2, 4, 8):
            for mode, tokens in (("quick", 32), ("full", 257)):
                self.assertEqual(runner["cases"](world, mode), [("dispatch", tokens), ("combine", tokens)])

    def test_auto_uses_the_original_scripts_at_32_tokens(self):
        for world in (2, 4, 8):
            cases = runner["auto_cases"](world)
            self.assertEqual(len(cases), 8 if world == 8 else 4)
            for name, script, flags in cases:
                self.assertEqual(flags[flags.index("--tokens") + 1], "32")
                self.assertNotIn("--machine-type", flags)
                if name.startswith("dispatch-"):
                    self.assertEqual(script, "test_dispatch.py")
                    self.assertIn("both", flags)
                else:
                    self.assertEqual(script, "test_combine.py")
                    self.assertIn("--with-dispatch", flags)
                    self.assertIn("--no-use-1g-huge-pages", flags)

    def test_auto_combine_requires_real_dispatch_and_notify_evidence(self):
        with tempfile.TemporaryDirectory() as location:
            directory = Path(location)
            rank_paths = [directory / f"rank-{rank}.json" for rank in range(2)]
            data = dict(
                world_size=2,
                tokens=32,
                checks=1,
                passed=True,
                source_sha256="sha",
                dispatch_checked=True,
                notify_checked=True,
            )
            for rank, path in enumerate(rank_paths):
                path.write_text(json.dumps(data | {"rank": rank}))
            verify = runner["verify_ranks"]
            verify(directory, 2, "sha", "combine-server-bf16", 32, auto=True)
            rank_paths[0].write_text(json.dumps(data | {"rank": 0, "notify_checked": False}))
            with self.assertRaisesRegex(ValueError, "Auto Combine did not validate"):
                verify(directory, 2, "sha", "combine-server-bf16", 32, auto=True)

    def test_rank_reports_fail_closed(self):
        with tempfile.TemporaryDirectory() as location:
            directory = Path(location)
            data = dict(
                world_size=2,
                passed=True,
                checks=4,
                source_sha256="sha",
                machine_type="mesh_pcie",
                transport="mte",
                check="combine",
                tokens=32,
            )
            first = directory / "rank-0.json"
            second = directory / "rank-1.json"
            first.write_text(json.dumps(data | {"rank": 0}))
            second.write_text(json.dumps(data | {"rank": 1}))
            verify = runner["verify_ranks"]
            verify(directory, 2, "sha", "combine", 32)
            for mutation in (
                {"passed": False},
                {"checks": 0},
                {"checks": True},
                {"source_sha256": "old"},
                {"machine_type": "mesh_clos"},
                {"transport": "udma"},
                {"check": "dispatch"},
                {"tokens": 33},
                {"rank": 1},
                {"world_size": 4},
            ):
                with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                    first.write_text(json.dumps(data | {"rank": 0} | mutation))
                    verify(directory, 2, "sha", "combine", 32)
            first.write_text(json.dumps(data | {"rank": 0}))
            second.unlink()
            with self.assertRaisesRegex(ValueError, "Missing or unexpected rank reports"):
                verify(directory, 2, "sha", "combine", 32)

    def test_cleanup_finds_nested_and_adopted_children(self):
        self.assertEqual(runner["descendants"]({2: 1, 3: 2, 4: 1, 5: 99, 6: 3}, 1), {2, 3, 4, 6})

    def test_timeout_also_reclaims_nested_sessions(self):
        run = runner["run"]
        process = mock.Mock()
        process.wait.side_effect = TimeoutError("timed out")
        group, children = mock.Mock(), mock.Mock()
        with tempfile.TemporaryDirectory() as directory:
            with mock.patch.dict(run.__globals__, stop_group=group, stop_children=children):
                with mock.patch.object(run.__globals__["subprocess"], "Popen", return_value=process):
                    with self.assertRaises(TimeoutError):
                        run(["test"], cwd=directory, env={}, log=Path(directory) / "test.log", timeout=1)
        group.assert_called_once_with(process)
        children.assert_called_once_with()

    def test_workflow_trust_and_finalization(self):
        workflows = ROOT / ".github/workflows"

        def read(name):
            return yaml.load((workflows / name).read_text(), Loader=yaml.BaseLoader)

        workflow = read("npu-ci.yml")
        self.assertEqual(set(workflow["on"]), {"workflow_dispatch"})
        self.assertEqual(workflow["on"]["workflow_dispatch"]["inputs"]["ci_mode"]["options"], ["quick", "full", "auto"])
        self.assertIn("inputs.ci_mode == 'auto'", workflow["concurrency"]["group"])
        jobs = workflow["jobs"]
        self.assertEqual(
            jobs["a5"]["runs-on"],
            [
                "self-hosted",
                "linux",
                "ascend950",
                "deepep-ci",
                "${{ inputs.ci_mode == 'auto' && 'deepep-auto-ht' || 'deepep-mesh-pcie' }}",
            ],
        )
        self.assertEqual(jobs["a5"]["permissions"], {"contents": "read"})
        self.assertIn("always()", jobs["finalize"]["if"])
        self.assertEqual(jobs["finalize"]["runs-on"], "ubuntu-24.04")
        self.assertEqual(workflow["concurrency"]["cancel-in-progress"], "false")
        self.assertEqual(jobs["a5"]["steps"][1]["with"]["fetch-depth"], "0")
        for job in jobs.values():
            for step in job["steps"]:
                if step.get("uses", "").startswith("actions/checkout"):
                    self.assertEqual(step["with"]["persist-credentials"], "false")
        pending = read("npu-status.yml")
        self.assertIn("pull_request_target", pending["on"])
        self.assertIn("default_branch", pending["jobs"]["pending"]["if"])
        comments = read("npu-comment.yml")
        self.assertEqual(set(comments["on"]), {"issue_comment"})
        self.assertIn("issue.pull_request", comments["jobs"]["dispatch"]["if"])
        for job in (pending["jobs"]["pending"], comments["jobs"]["dispatch"]):
            checkout = job["steps"][0]["with"]
            self.assertEqual(checkout, {"ref": "${{ github.workflow_sha }}", "persist-credentials": "false"})
        for name in ("cpu-ci.yml", "ci-contract.yml"):
            automatic = read(name)
            self.assertIn("pull_request", automatic["on"])
            self.assertFalse(
                any("paths" in trigger for trigger in automatic["on"].values() if isinstance(trigger, dict))
            )


if __name__ == "__main__":
    unittest.main()
