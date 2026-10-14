"""DataLoader iterator ownership for annotation backing-file lifetimes."""
from __future__ import annotations

import weakref
from torch.utils.data import DataLoader


class WorkerRegistry:
    """Weak iterator references plus independent handles for every live worker."""

    def __init__(self) -> None:
        self.iterators: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
        self.workers: dict[int, object] = {}

    def register(self, iterator, workers) -> None:
        handles = tuple(workers)
        self.iterators[iterator] = handles
        self.workers.update((worker.pid, worker) for worker in handles if worker.pid is not None)

    def prune_dead(self) -> None:
        self.workers = {pid: worker for pid, worker in self.workers.items() if worker.is_alive()}


class ManagedDataLoader(DataLoader):
    """Ordinary DataLoader that weakly registers live multiprocessing iterators."""

    def __init__(self, *args, iterator_registry: WorkerRegistry | weakref.WeakKeyDictionary | weakref.WeakSet | None = None, **kwargs):
        self._iterator_registry = iterator_registry
        super().__init__(*args, **kwargs)

    def __iter__(self):
        iterator = super().__iter__()
        if self._iterator_registry is not None and getattr(iterator, "_num_workers", 0) > 0:
            if isinstance(self._iterator_registry, WorkerRegistry):
                self._iterator_registry.register(iterator, getattr(iterator, "_workers", ()) or ())
            elif isinstance(self._iterator_registry, weakref.WeakKeyDictionary):
                self._iterator_registry[iterator] = tuple(getattr(iterator, "_workers", ()) or ())
            else:
                self._iterator_registry.add(iterator)
        return iterator


def shutdown_iterators(registry: WorkerRegistry | weakref.WeakKeyDictionary | weakref.WeakSet) -> None:
    """Stop and confirm every live worker before annotation files are disposed."""
    failures = []
    completed = []
    if isinstance(registry, WorkerRegistry):
        iterators = list(registry.iterators.keys())
        independent_workers = list(registry.workers.values())
    else:
        iterators = list(registry.keys()) if isinstance(registry, weakref.WeakKeyDictionary) else list(registry)
        independent_workers = []
    for iterator in iterators:
        registered_workers = (registry.iterators.get(iterator, ()) if isinstance(registry, WorkerRegistry) else registry.get(iterator, ())) if isinstance(registry, (WorkerRegistry, weakref.WeakKeyDictionary)) else ()
        workers = list(registered_workers or getattr(iterator, "_workers", ()) or ())
        try:
            shutdown = getattr(iterator, "_shutdown_workers", None)
            if shutdown is not None:
                shutdown()
            alive = [worker for worker in workers if worker.is_alive()]
            for worker in alive:
                worker.join(timeout=1.0)
            alive = [worker for worker in workers if worker.is_alive()]
            for worker in alive:
                worker.terminate()
            for worker in alive:
                worker.join(timeout=2.0)
            alive = [worker for worker in workers if worker.is_alive()]
            for worker in alive:
                worker.kill()
            for worker in alive:
                worker.join(timeout=2.0)
            alive = [worker for worker in workers if worker.is_alive()]
            if alive:
                failures.append(RuntimeError(
                    "DataLoader workers remain alive after shutdown escalation: "
                    f"pids={[worker.pid for worker in alive]!r}."
                ))
            else:
                completed.append(iterator)
        except BaseException as exc:
            failures.append(exc)
    for iterator in completed:
        if isinstance(registry, WorkerRegistry):
            registry.iterators.pop(iterator, None)
        elif isinstance(registry, weakref.WeakKeyDictionary):
            registry.pop(iterator, None)
        else:
            registry.discard(iterator)
    orphan_alive = [worker for worker in independent_workers if worker.is_alive()]
    for worker in orphan_alive:
        worker.terminate()
    for worker in orphan_alive:
        worker.join(timeout=2.0)
    orphan_alive = [worker for worker in orphan_alive if worker.is_alive()]
    for worker in orphan_alive:
        worker.kill()
    for worker in orphan_alive:
        worker.join(timeout=2.0)
    if orphan_alive and any(worker.is_alive() for worker in orphan_alive):
        failures.append(RuntimeError(f"Independent DataLoader worker handles remain alive: pids={[worker.pid for worker in orphan_alive if worker.is_alive()]!r}."))
    if isinstance(registry, WorkerRegistry):
        registry.prune_dead()
    if failures:
        raise RuntimeError(f"Failed to confirm shutdown of {len(failures)} DataLoader iterator(s); annotation backing retained.") from failures[0]
