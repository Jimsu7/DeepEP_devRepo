"""Single-host preflight for backends that use the Direct MTE V1/V2 kernels."""

from pathlib import Path
import uuid

from ..direct import api
from ..._machine import gather_records


def host_identity():
    # Hostname/IP can be shared or differ across containers. A Linux boot ID
    # identifies the current OS instance; unavailable evidence fails closed.
    boot = uuid.UUID(Path("/proc/sys/kernel/random/boot_id").read_text().strip())
    if boot.int == 0:
        raise ValueError("Linux boot ID is unset")
    return str(boot)


def _check_mesh_only_group(records):
    if any(record is None for record in records):
        raise ValueError("mesh_only requires topology evidence from every EP rank")
    if len({(r["topology_sha256"], r["mesh_instance"]) for r in records}) != 1:
        raise ValueError("mesh_only requires all EP ranks in the same driver topology and Mesh instance")
    local_ids = {r["local_id"] for r in records}
    if len(local_ids) != len(records) or len({r["physical_device"] for r in records}) != len(records):
        raise ValueError("mesh_only has duplicate physical devices or local IDs in the EP group")
    for rank, record in enumerate(records):
        missing = local_ids.difference([record["local_id"]], record["mte_peers"])
        if missing:
            raise ValueError(f"mesh_only rank {rank} has no active UB_MEM link to local IDs {sorted(missing)}")
    # Parallel edges can join the same nodes. Their indices refer to the shared
    # driver file checked above, so both endpoints must have activated one common edge.
    for rank, record in enumerate(records):
        for peer in records[rank + 1 :]:
            edges = record["mte_peer_edges"].get(peer["local_id"], ())
            reverse = peer["mte_peer_edges"].get(record["local_id"], ())
            if set(edges).isdisjoint(reverse):
                raise ValueError(
                    f"mesh_only local IDs {record['local_id']} and {peer['local_id']} have no common active UB_MEM edge"
                )


def prepare(group, options, selection=None):
    kind = selection["machine_type"] if selection is not None else "mesh_pcie"
    if group is None:
        raise ValueError(f"{kind} requires an EP ProcessGroup or MPI communicator")
    record = {"host": None, "error": None}
    try:
        if options.get("udma_schedule", "peer") != "peer":
            raise ValueError(f"{kind} does not support the UDMA token schedule")
        record["host"] = host_identity()
        if kind == "mesh_only":
            fields = ("physical_device", "local_id", "mte_peers", "mte_peer_edges", "mesh_instance", "topology_sha256")
            mesh = {key: selection[key] for key in fields}
            if not mesh["mesh_instance"] or mesh["mesh_instance"] == "unknown" or not mesh["topology_sha256"]:
                raise ValueError("mesh_only requires a known Mesh instance and driver topology digest")
            record["mesh"] = mesh
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
    records = gather_records(group, record)
    errors = [(rank, record["error"]) for rank, record in enumerate(records) if record["error"]]
    if errors:
        raise RuntimeError(f"{kind} preflight failed collectively: {errors}")
    if len({record["host"] for record in records}) != 1:
        raise ValueError(f"{kind} MTE requires all EP ranks on the same host")
    if any("mesh" in r for r in records):
        _check_mesh_only_group([r.get("mesh") for r in records])


class _MappedMte:
    def _validate_native_mappings(self, group):
        errors = []
        try:
            errors = list(self._native.mte_mapping_errors())
        except Exception as exc:
            errors = [f"mapping query failed (rebuild the native extension): {type(exc).__name__}: {exc}"]
        try:
            records = gather_records(group, errors)
            failures = [(rank, errors) for rank, errors in enumerate(records) if errors]
            if failures:
                raise RuntimeError(f"Direct MTE mapping check failed collectively: {failures}")
        except Exception as error:
            # No DeepEP operation has launched. Avoid a device/SHMEM barrier on
            # precisely the peer mappings which were rejected or are unknown.
            try:
                self._native.abort_initialization()
            except Exception as cleanup_error:
                error.add_note(f"native initialization cleanup: {cleanup_error}")
            finally:
                self._destroyed = True
                self._native = None
            raise


class Buffer(_MappedMte, api.Buffer):
    pass


class ElasticBuffer(_MappedMte, api.ElasticBuffer):
    pass


def buffer_class(name):
    return {"Buffer": Buffer, "ElasticBuffer": ElasticBuffer}[name]
